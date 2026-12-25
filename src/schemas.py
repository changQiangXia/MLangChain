"""Core Pydantic v2 data schemas for SFT & DPO synthesis."""

from __future__ import annotations

from enum import Enum
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class TaskType(str, Enum):
    """High-level task categories for task-aware synthesis and verification."""

    CODE = "code"
    REASONING = "reasoning"
    EXPLANATION = "explanation"
    CREATIVE = "creative"
    QA = "qa"


class SFTExample(BaseModel):
    """Canonical representation of one supervised fine-tuning sample."""

    instruction: str = Field(..., min_length=1, description="User instruction / prompt")
    input: str = Field(default="", description="Optional auxiliary context or input")
    output: str = Field(..., min_length=1, description="Assistant target response")
    system_prompt: str = Field(default="", description="Optional system prompt")
    reasoning_trace: Optional[str] = Field(
        default=None,
        description="Optional reasoning chain captured from deepseek-reasoner",
    )

    @property
    def full_prompt(self) -> str:
        if self.input.strip():
            return f"{self.instruction.strip()}\n\n{self.input.strip()}"
        return self.instruction.strip()

    def formatted_output(self, include_think: bool = True) -> str:
        """Return assistant response, optionally prefixed with <think>...</think>."""
        if include_think and self.reasoning_trace and self.reasoning_trace.strip():
            trace = self.reasoning_trace.strip()
            return f"<think>\n{trace}\n</think>\n\n{self.output.strip()}"
        return self.output.strip()

    def to_messages(self, include_think: bool = True) -> Dict[str, Any]:
        """Export to standard OpenAI / LLaMA-Factory chat `messages` format."""
        messages: List[Dict[str, str]] = []
        if self.system_prompt.strip():
            messages.append({"role": "system", "content": self.system_prompt.strip()})
        messages.append({"role": "user", "content": self.full_prompt})
        messages.append(
            {"role": "assistant", "content": self.formatted_output(include_think=include_think)}
        )
        return {"messages": messages}

    def to_sharegpt(self, include_think: bool = True) -> Dict[str, Any]:
        """Export to ShareGPT `conversations` format."""
        conversations: List[Dict[str, str]] = []
        if self.system_prompt.strip():
            conversations.append({"from": "system", "value": self.system_prompt.strip()})
        conversations.append({"from": "human", "value": self.full_prompt})
        conversations.append(
            {"from": "gpt", "value": self.formatted_output(include_think=include_think)}
        )
        return {"conversations": conversations}

    def to_alpaca(self, include_think: bool = True) -> Dict[str, str]:
        """Export to Alpaca instruction/input/output format."""
        return {
            "instruction": self.instruction.strip(),
            "input": self.input.strip(),
            "output": self.formatted_output(include_think=include_think),
        }


class DPOPair(BaseModel):
    """Preference pair harvested automatically from Best-of-N or Refinement."""

    prompt: str = Field(..., min_length=1)
    chosen: str = Field(..., min_length=1)
    rejected: str = Field(..., min_length=1)
    source: str = Field(
        default="best_of_n",
        description="execution_verified | best_of_n | refinement",
    )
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


class ImprovementFix(BaseModel):
    """One targeted fix recommended by the Critic."""

    location: str = Field(default="")
    problem: str = Field(default="")
    suggestion: str = Field(default="")


class ImprovementGuide(BaseModel):
    """Structured edit guide passed from Critic to Refiner."""

    keep: List[str] = Field(default_factory=list)
    fix: List[ImprovementFix] = Field(default_factory=list)
    add: List[str] = Field(default_factory=list)


class ChecklistItem(BaseModel):
    """One atomic verification item evaluated as pass / partial / fail."""

    criterion: str
    status: str = Field(default="pass", description="pass | partial | fail")
    weight: float = Field(default=1.0, gt=0.0)
    note: str = Field(default="")


class CritiqueResult(BaseModel):
    """Structured evaluation result from Critic."""

    score: float = Field(..., ge=0.0, le=10.0)
    dimension_scores: Dict[str, float] = Field(default_factory=dict)
    checklist: List[ChecklistItem] = Field(default_factory=list)
    feedback: str = Field(default="")
    issues: List[str] = Field(default_factory=list)
    improvement_guide: Optional[ImprovementGuide] = None
    verification_passed: Optional[bool] = Field(
        default=None,
        description="Deterministic verification result (e.g. sandbox unit tests)",
    )
    verification_summary: str = Field(default="")


class UsageStats(BaseModel):
    """Token and cost telemetry (including DeepSeek prefix cache hits)."""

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
        if self.prompt_tokens <= 0:
            return 0.0
        return self.prompt_cache_hit_tokens / self.prompt_tokens


class SynthesisRecord(BaseModel):
    """Complete output and audit trail for a single synthesis task."""

    task_id: str
    original_task: str
    evolved_task: str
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
