"""DeepSeek-native async OpenAI-compatible LLM client with telemetry and retries."""

from __future__ import annotations

import asyncio
import os
import random
import ssl
from typing import Any, Dict, List, Optional, Protocol, Type, TypeVar

import certifi
import httpx
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    InternalServerError,
    RateLimitError,
)
from pydantic import BaseModel

from config.settings import Settings, settings as default_settings
from src.core.json_parser import safe_json_loads
from src.schemas import UsageStats

T = TypeVar("T", bound=BaseModel)


def _build_ssl_context() -> ssl.SSLContext:
    """Build an SSLContext with standard certifi roots plus optional SSL_CERT_FILE.

    Handles environments where SSL_CERT_FILE points to a local proxy CA while
    NO_PROXY routes api.deepseek.com directly.
    """
    ctx = ssl.create_default_context(cafile=certifi.where())
    extra_ca = os.environ.get("SSL_CERT_FILE")
    if extra_ca and os.path.isfile(extra_ca):
        try:
            ctx.load_verify_locations(cafile=extra_ca)
        except OSError:
            pass
    return ctx


class LLMResponse(BaseModel):
    """Normalized response from a chat completion call."""

    content: str
    reasoning_content: Optional[str] = None
    model: str = ""
    usage: UsageStats = UsageStats()


class LLMClientProtocol(Protocol):
    """Minimal async interface implemented by DeepSeekClient and test doubles."""

    usage: UsageStats

    async def complete(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> LLMResponse: ...

    async def complete_json(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        response_model: Optional[Type[T]] = None,
    ) -> tuple[Any, LLMResponse]: ...


class DeepSeekClient:
    """Stateless-per-call async client for DeepSeek API (and OpenAI-compatible endpoints)."""

    RETRYABLE_ERRORS = (
        APITimeoutError,
        APIConnectionError,
        RateLimitError,
        InternalServerError,
    )

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        app_settings: Optional[Settings] = None,
    ):
        self.settings = app_settings or default_settings
        resolved_key = api_key or self.settings.api_key
        if not resolved_key:
            raise ValueError(
                "未检测到 API Key。请在 .env 中配置 DEEPSEEK_API_KEY（或 OPENAI_API_KEY）。"
            )
        resolved_url = base_url or self.settings.base_url
        self._http_client = httpx.AsyncClient(
            verify=_build_ssl_context(),
            timeout=self.settings.request_timeout,
        )
        self._client = AsyncOpenAI(
            api_key=resolved_key,
            base_url=resolved_url,
            timeout=self.settings.request_timeout,
            http_client=self._http_client,
        )
        self.usage = UsageStats()

    @staticmethod
    def _is_reasoner(model: str) -> bool:
        return "reasoner" in model.lower() or "r1" in model.lower()

    def _estimate_cost_cny(
        self,
        model: str,
        prompt_tokens: int,
        cache_hit_tokens: int,
        completion_tokens: int,
    ) -> float:
        miss_tokens = max(0, prompt_tokens - cache_hit_tokens)
        if self._is_reasoner(model):
            hit_p = self.settings.price_reasoner_cache_hit_cny
            miss_p = self.settings.price_reasoner_cache_miss_cny
            out_p = self.settings.price_reasoner_output_cny
        else:
            hit_p = self.settings.price_chat_cache_hit_cny
            miss_p = self.settings.price_chat_cache_miss_cny
            out_p = self.settings.price_chat_output_cny

        cost = (
            cache_hit_tokens * hit_p
            + miss_tokens * miss_p
            + completion_tokens * out_p
        ) / 1_000_000.0
        return round(cost, 6)

    def _extract_usage(self, raw_usage: Any, model: str) -> UsageStats:
        if raw_usage is None:
            return UsageStats(calls=1)
        prompt_tokens = int(getattr(raw_usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(raw_usage, "completion_tokens", 0) or 0)

        cache_hit = int(getattr(raw_usage, "prompt_cache_hit_tokens", 0) or 0)
        if cache_hit == 0:
            details = getattr(raw_usage, "prompt_tokens_details", None)
            if details is not None:
                cache_hit = int(getattr(details, "cached_tokens", 0) or 0)
        if cache_hit == 0 and hasattr(raw_usage, "model_extra") and raw_usage.model_extra:
            cache_hit = int(raw_usage.model_extra.get("prompt_cache_hit_tokens", 0) or 0)

        cost = self._estimate_cost_cny(model, prompt_tokens, cache_hit, completion_tokens)
        return UsageStats(
            calls=1,
            prompt_tokens=prompt_tokens,
            prompt_cache_hit_tokens=cache_hit,
            completion_tokens=completion_tokens,
            estimated_cost_cny=cost,
        )

    async def complete(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> LLMResponse:
        target_model = model or self.settings.generator_model
        is_reasoner = self._is_reasoner(target_model)
        # DeepSeek reasoner shares max_tokens across reasoning_content + final content
        effective_max_tokens = max(max_tokens, 8192) if is_reasoner else max_tokens
        kwargs: Dict[str, Any] = {
            "model": target_model,
            "messages": messages,
            "max_tokens": effective_max_tokens,
        }
        # DeepSeek reasoner models ignore/reject temperature and json_object in some API revisions
        if not is_reasoner:
            kwargs["temperature"] = temperature
            if json_mode:
                kwargs["response_format"] = {"type": "json_object"}

        last_exc: Optional[Exception] = None
        for attempt in range(self.settings.max_retries):
            try:
                resp = await self._client.chat.completions.create(**kwargs)
                msg = resp.choices[0].message
                content = msg.content or ""
                reasoning = getattr(msg, "reasoning_content", None)
                if reasoning is None and hasattr(msg, "model_extra") and msg.model_extra:
                    reasoning = msg.model_extra.get("reasoning_content")

                call_usage = self._extract_usage(resp.usage, target_model)
                self.usage.add(call_usage)
                return LLMResponse(
                    content=content,
                    reasoning_content=reasoning,
                    model=target_model,
                    usage=call_usage,
                )
            except self.RETRYABLE_ERRORS as exc:
                last_exc = exc
                if attempt == self.settings.max_retries - 1:
                    raise
                delay = (2**attempt) + random.uniform(0.1, 0.6)
                await asyncio.sleep(delay)

        raise RuntimeError(f"LLM 请求失败: {last_exc}")

    async def complete_json(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        response_model: Optional[Type[T]] = None,
    ) -> tuple[Any, LLMResponse]:
        """Request a JSON object, parse safely, and optionally validate via Pydantic."""
        resp = await self.complete(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )

        def _coerce_dict(obj: Any) -> Optional[dict]:
            if isinstance(obj, dict):
                return obj
            if isinstance(obj, list) and len(obj) == 1 and isinstance(obj[0], dict):
                return obj[0]
            return None

        parsed = _coerce_dict(safe_json_loads(resp.content, default=None))

        # Single repair retry if JSON parsing fails or returned non-object
        if parsed is None:
            repair_messages = list(messages) + [
                {"role": "assistant", "content": resp.content[:1500]},
                {
                    "role": "user",
                    "content": "上一次回复不是合法的 JSON 对象（必须是 {...}）。请只输出一个合法 JSON 对象，不要包含额外解释。",
                },
            ]
            repair_resp = await self.complete(
                repair_messages,
                model=model,
                temperature=0.2,
                max_tokens=max_tokens,
                json_mode=True,
            )
            resp.usage.add(repair_resp.usage)
            resp = LLMResponse(
                content=repair_resp.content,
                reasoning_content=repair_resp.reasoning_content or resp.reasoning_content,
                model=repair_resp.model,
                usage=resp.usage,
            )
            parsed = _coerce_dict(safe_json_loads(resp.content, default=None))

        if parsed is None:
            raise ValueError(f"无法将模型输出解析为合法 JSON 对象: {resp.content[:200]}")

        if response_model is not None:
            return response_model.model_validate(parsed), resp
        return parsed, resp

    async def aclose(self) -> None:
        await self._client.close()
        await self._http_client.aclose()
