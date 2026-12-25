"""Shared deterministic FakeDeepSeekClient for 100% offline unit & workflow tests."""

from __future__ import annotations

import json
from typing import Any, Callable, Dict, List, Optional, Type, TypeVar

from pydantic import BaseModel

from src.core.json_parser import safe_json_loads
from src.llm.deepseek_client import LLMResponse
from src.schemas import UsageStats

T = TypeVar("T", bound=BaseModel)


class FakeDeepSeekClient:
    """Scriptable async test double matching LLMClientProtocol."""

    def __init__(
        self,
        handler: Callable[[List[Dict[str, str]], Dict[str, Any]], tuple[str, Optional[str]] | str],
    ):
        self._handler = handler
        self.usage = UsageStats()
        self.call_log: List[Dict[str, Any]] = []

    async def complete(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> LLMResponse:
        meta = {
            "model": model or "deepseek-chat",
            "temperature": temperature,
            "max_tokens": max_tokens,
            "json_mode": json_mode,
        }
        self.call_log.append({"messages": messages, **meta})
        out = self._handler(messages, meta)
        if isinstance(out, tuple):
            content, reasoning = out
        else:
            content, reasoning = out, None

        call_usage = UsageStats(
            calls=1,
            prompt_tokens=120,
            prompt_cache_hit_tokens=60,
            completion_tokens=80,
            estimated_cost_cny=0.000372,
        )
        self.usage.add(call_usage)
        return LLMResponse(
            content=content,
            reasoning_content=reasoning,
            model=meta["model"],
            usage=call_usage,
        )

    async def complete_json(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        response_model: Optional[Type[T]] = None,
    ) -> tuple[Any, LLMResponse]:
        resp = await self.complete(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            json_mode=True,
        )
        parsed = safe_json_loads(resp.content, default=None)
        if parsed is None:
            raise ValueError(f"Fake LLM returned non-JSON: {resp.content}")
        if response_model is not None:
            return response_model.model_validate(parsed), resp
        return parsed, resp


def jdump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False)
