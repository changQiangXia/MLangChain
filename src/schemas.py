"""Core Pydantic v2 data schemas for SFT & DPO synthesis."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TaskType(str, Enum):
    """Focused task categories driving synthesis and verification routing."""

    CODE = "code"
    REASONING = "reasoning"
    GENERAL = "general"


class SFTExample(BaseModel):
    """Canonical supervised fine-tuning sample."""

    instruction: str = Field(..., min_length=1)
    input: str = Field(default="")
    output: str = Field(..., min_length=1)
    system_prompt: str = Field(default="")
    reasoning_trace: Optional[str] = Field(
        default=None,
        description="Optional reasoning chain captured from deepseek-reasoner",
    )

    @property
    def full_prompt(self) -> str:
        return f"{self.instruction.strip()}\n\n{self.input.strip()}" if self.input.strip() else self.instruction.strip()

    def formatted_output(self, include_think: bool = True) -> str:
        if include_think and self.reasoning_trace and self.reasoning_trace.strip():
            return f"<think>\n{self.reasoning_trace.strip()}\n</think>\n\n{self.output.strip()}"
        return self.output.strip()

    def to_messages(self, include_think: bool = True) -> Dict[str, Any]:
        msgs: List[Dict[str, str]] = []
        if self.system_prompt.strip():
            msgs.append({"role": "system", "content": self.system_prompt.strip()})
        msgs.append({"role": "user", "content": self.full_prompt})
        msgs.append({"role": "assistant", "content": self.formatted_output(include_think=include_think)})
        return {"messages": msgs}

    def to_sharegpt(self, include_think: bool = True) -> Dict[str, Any]:
        convs: List[Dict[str, str]] = []
        if self.system_prompt.strip():
            convs.append({"from": "system", "value": self.system_prompt.strip()})
        convs.append({"from": "human", "value": self.full_prompt})
        convs.append({"from": "gpt", "value": self.formatted_output(include_think=include_think)})
        return {"conversations": convs}

    def to_alpaca(self, include_think: bool = True) -> Dict[str, str]:
        return {
            "instruction": self.instruction.strip(),
            "input": self.input.strip(),
            "output": self.formatted_output(include_think=include_think),
        }


class DPOPair(BaseModel):
    """Preference pair harvested from execution verification, swap-checked Best-of-N, or refinement."""

    prompt: str = Field(..., min_length=1)
    chosen: str = Field(..., min_length=1)
    rejected: str = Field(..., min_length=1)
    source: str = Field(default="best_of_n", description="execution_verified | best_of_n | refinement")
    score_margin: float = Field(default=0.0, ge=0.0)
    task_type: str = Field(default="")
    reason: str = Field(default="")

    def to_dpo_dict(self) -> Dict[str, Any]:
        return {
            "prompt": self.prompt,
            "chosen": self.chosen,
            "rejected": self.rejected,
            "metadata": {
                "source": self.source,
                "score_margin": round(self.score_margin, 3),
                "task_type": self.task_type,
                "reason": self.reason,
            },
        }


class ChecklistItem(BaseModel):
    """Atomic check item evaluated strictly as pass (1.0) / partial (0.5) / fail (0.0)."""

    criterion: str
    status: str = Field(default="pass", description="pass | partial | fail")
    weight: float = Field(default=1.0, gt=0.0)
    note: str = Field(default="")


class ImprovementFix(BaseModel):
    location: str = Field(default="")
    problem: str = Field(default="")
    suggestion: str = Field(default="")


class ImprovementGuide(BaseModel):
    keep: List[str] = Field(default_factory=list)
    fix: List[ImprovementFix] = Field(default_factory=list)
    add: List[str] = Field(default_factory=list)


class CritiqueResult(BaseModel):
    score: float = Field(..., ge=0.0, le=10.0)
    checklist: List[ChecklistItem] = Field(default_factory=list)
    feedback: str = Field(default="")
    issues: List[str] = Field(default_factory=list)
    improvement_guide: Optional[ImprovementGuide] = None
    verification_passed: Optional[bool] = None
    verification_summary: str = Field(default="")


class UsageStats(BaseModel):
    """Token and cost telemetry (including DeepSeek KV prefix cache hits)."""

    calls: int = 0
    prompt_tokens: int = 0
    prompt_cache_hit_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_cny: float = 0.0

    def add(self, other: "UsageStats") -> None:
        self.calls += other.calls
        self.prompt_tokens += other.prompt_tokens
        self.prompt_cache_hit_tokens += other.prompt_cache_hit_tokens
        self.completion_tokens += other.completion_tokens
        self.estimated_cost_cny = round(self.estimated_cost_cny + other.estimated_cost_cny, 6)

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def cache_hit_rate(self) -> float:
        return self.prompt_cache_hit_tokens / self.prompt_tokens if self.prompt_tokens > 0 else 0.0


class SynthesisRecord(BaseModel):
    """Complete output and audit trail for a single synthesis task."""

    task_id: str
    task: str
    task_type: TaskType
    success: bool = False
    score: float = 0.0
    iterations: int = 0
    stopped_reason: str = ""
    example: Optional[SFTExample] = None
    dpo_pairs: List[DPOPair] = Field(default_factory=list)
    iteration_history: List[Dict[str, Any]] = Field(default_factory=list)
    usage: UsageStats = Field(default_factory=UsageStats)
    error: Optional[str] = None
