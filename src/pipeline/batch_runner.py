"""Async bounded-concurrency batch runner with JSONL checkpoint/resume & MinHash-LSH dedup."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Type, TypeVar

from pydantic import BaseModel, Field

from config.settings import Settings, settings as default_settings
from src.core.deduplicator import MinHashDeduplicator
from src.core.exporters import SFTFormat, export_bundle
from src.graph.workflow import SynthesisWorkflow
from src.llm.deepseek_client import LLMClientProtocol, LLMResponse
from src.schemas import SynthesisRecord, UsageStats

T = TypeVar("T", bound=BaseModel)


class _ScopedLLMProxy:
    """Per-task telemetry proxy around a shared async LLM client."""

    def __init__(self, inner: LLMClientProtocol):
        self._inner = inner
        self.usage = UsageStats()

    async def complete(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: int = 4096,
        json_mode: bool = False,
    ) -> LLMResponse:
        resp = await self._inner.complete(
            messages, model=model, temperature=temperature, max_tokens=max_tokens, json_mode=json_mode
        )
        self.usage.add(resp.usage)
        return resp

    async def complete_json(
        self,
        messages: List[Dict[str, str]],
        *,
        model: Optional[str] = None,
        temperature: float = 0.2,
        max_tokens: int = 4096,
        response_model: Optional[Type[T]] = None,
    ) -> tuple[Any, LLMResponse]:
        parsed, resp = await self._inner.complete_json(
            messages,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_model=response_model,
        )
        self.usage.add(resp.usage)
        return parsed, resp


class BatchSummary(BaseModel):
    total_tasks: int = 0
    resumed_from_checkpoint: int = 0
    accepted_sft: int = 0
    filtered_low_score: int = 0
    filtered_duplicate: int = 0
    failed: int = 0
    harvested_dpo_pairs: int = 0
    verifiable_dpo_pairs: int = 0
    avg_score: float = 0.0
    usage: UsageStats = Field(default_factory=UsageStats)
    exported_files: Dict[str, str] = Field(default_factory=dict)


class BatchRunner:
    """Runs SynthesisWorkflow across a seed list with concurrency, checkpointing, and dedup."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        *,
        app_settings: Optional[Settings] = None,
        max_concurrency: Optional[int] = None,
        min_quality_score: float = 7.5,
        dedup_threshold: float = 0.80,
        enable_dedup: bool = True,
        best_of_n: Optional[int] = None,
        quality_threshold: Optional[float] = None,
        max_iterations: Optional[int] = None,
        use_checklist: Optional[bool] = None,
        enable_swap_check: Optional[bool] = None,
        enable_code_tests: bool = True,
    ):
        self.llm = llm
        self.settings = app_settings or default_settings
        self.max_concurrency = max_concurrency if max_concurrency is not None else self.settings.max_concurrency
        self.min_quality_score = min_quality_score
        self.dedup_threshold = dedup_threshold
        self.enable_dedup = enable_dedup
        self.workflow_kwargs = dict(
            app_settings=self.settings,
            best_of_n=best_of_n,
            quality_threshold=quality_threshold,
            max_iterations=max_iterations,
            use_checklist=use_checklist,
            enable_swap_check=enable_swap_check,
            enable_code_tests=enable_code_tests,
        )

    @staticmethod
    def _load_checkpoint(ckpt_path: Path) -> Dict[str, SynthesisRecord]:
        loaded: Dict[str, SynthesisRecord] = {}
        if not ckpt_path.exists():
            return loaded
        with ckpt_path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    rec = SynthesisRecord.model_validate_json(line)
                    loaded[rec.task_id] = rec
                except Exception:
                    continue
        return loaded

    async def run(
        self,
        tasks: Sequence[str],
        output_dir: str | Path,
        *,
        formats: Sequence[SFTFormat] = ("messages", "alpaca"),
        resume: bool = True,
        on_task_done: Optional[Callable[[SynthesisRecord, int, int], None]] = None,
    ) -> tuple[List[SynthesisRecord], BatchSummary]:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = out_dir / "checkpoint.jsonl"

        clean_tasks = [t.strip() for t in tasks if t and t.strip()]
        items = [(SynthesisWorkflow.make_task_id(t), t) for t in clean_tasks]

        completed = self._load_checkpoint(ckpt_path) if resume else {}
        resumed = sum(1 for tid, _ in items if tid in completed and completed[tid].success)
        pending = [(tid, t) for tid, t in items if tid not in completed or not completed[tid].success]

        sem = asyncio.Semaphore(max(1, self.max_concurrency))
        lock = asyncio.Lock()
        done_counter = resumed
        total = len(items)

        async def _run_one(tid: str, text: str) -> SynthesisRecord:
            nonlocal done_counter
            async with sem:
                wf = SynthesisWorkflow(_ScopedLLMProxy(self.llm), **self.workflow_kwargs)
                rec = await wf.arun(text, task_id=tid)
            async with lock:
                with ckpt_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec.model_dump(mode="json"), ensure_ascii=False) + "\n")
                completed[tid] = rec
                done_counter += 1
                if on_task_done is not None:
                    on_task_done(rec, done_counter, total)
            return rec

        if pending:
            await asyncio.gather(*(_run_one(tid, text) for tid, text in pending))

        ordered = [completed[tid] for tid, _ in items if tid in completed]
        dedup = MinHashDeduplicator(threshold=self.dedup_threshold)
        accepted: List[SynthesisRecord] = []
        filtered_low = filtered_dup = failed = 0
        total_usage = UsageStats()

        for rec in ordered:
            total_usage.add(rec.usage)
            if not rec.success or rec.example is None:
                failed += 1
                continue
            if rec.score < self.min_quality_score:
                filtered_low += 1
                continue
            if self.enable_dedup:
                is_dup, _ = dedup.is_duplicate_and_add(f"{rec.example.instruction}\n{rec.example.output}")
                if is_dup:
                    filtered_dup += 1
                    continue
            accepted.append(rec)

        exported = export_bundle(
            accepted, out_dir, formats=formats, include_think=self.settings.include_reasoning_trace
        )
        summary = BatchSummary(
            total_tasks=total,
            resumed_from_checkpoint=resumed,
            accepted_sft=len(accepted),
            filtered_low_score=filtered_low,
            filtered_duplicate=filtered_dup,
            failed=failed,
            harvested_dpo_pairs=sum(len(r.dpo_pairs) for r in accepted),
            verifiable_dpo_pairs=sum(
                1 for r in accepted for p in r.dpo_pairs if p.source == "execution_verified"
            ),
            avg_score=round(sum(r.score for r in accepted) / len(accepted), 2) if accepted else 0.0,
            usage=total_usage,
            exported_files={k: str(v) for k, v in exported.items()},
        )
        (out_dir / "summary.json").write_text(
            json.dumps(summary.model_dump(mode="json"), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return accepted, summary
