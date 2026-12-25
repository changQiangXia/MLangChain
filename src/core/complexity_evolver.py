"""Evol-Instruct style instruction complexity evaluator and pre-generation evolver.

Unlike naive post-hoc warnings, this module runs BEFORE generation to upgrade
overly simple seed prompts (e.g. "什么是梯度下降") into richer, higher-value
training instructions while leaving already-complex prompts untouched.
"""

from __future__ import annotations

import random
import re
from typing import Optional
from pydantic import BaseModel, Field

from src.llm.deepseek_client import LLMClientProtocol
from src.schemas import TaskType


class EvolutionResult(BaseModel):
    original_instruction: str
    evolved_instruction: str
    was_evolved: bool = False
    complexity_score: float = Field(ge=0.0, le=1.0)
    strategy: str = "none"


_COMPLEX_CUES = (
    "对比", "权衡", "推导", "证明", "时间复杂度", "空间复杂度", "边界", "异常",
    "优化", "设计", "实现", "结合", "场景", "局限", "失败案例", "trade-off",
    "compare", "derive", "prove", "complexity", "edge case", "optimize",
)
_SIMPLE_CUES = (
    "什么是", "简述", "介绍一下", "定义", "概念是什么", "what is", "define ",
)

_STRATEGIES_BY_TYPE: dict[TaskType, list[tuple[str, str]]] = {
    TaskType.CODE: [
        ("constraints", "增加明确的时间/空间复杂度约束以及边界输入要求（如空输入、大规模数据）"),
        ("robustness", "要求提供清晰的模块化实现、关键边界处理以及可运行的断言测试用例"),
    ],
    TaskType.REASONING: [
        ("multi_step", "增加一步深入推导或反例分析要求，促使回答展示完整思维链"),
        ("generalization", "将具体特例推广到一般情形或分析前提条件失效时的结论"),
    ],
    TaskType.EXPLANATION: [
        ("mechanism_and_tradeoff", "从单纯概念解释升级为：核心原理 + 与相近方法的关键差异 + 典型失效/适用边界"),
        ("concrete_scenario", "结合一个真实的工程/科研具体场景，要求解释其为什么有效以及如何调优"),
    ],
    TaskType.CREATIVE: [
        ("constraints", "增加具体的视角、受众或结构约束，使创作更有针对性"),
    ],
    TaskType.QA: [
        ("concretize", "补充清晰的前提条件和可落地输出要求，避免宽泛空洞的问题"),
    ],
}


def estimate_complexity(instruction: str) -> float:
    """Fast deterministic complexity heuristic in [0.0, 1.0]."""
    text = instruction.strip()
    if not text:
        return 0.0

    score = 0.30
    length = len(text)
    if length < 15:
        score -= 0.15
    elif length >= 40:
        score += 0.15
    if length >= 90:
        score += 0.15

    lower = text.lower()
    complex_hits = sum(1 for kw in _COMPLEX_CUES if kw in lower)
    simple_hits = sum(1 for kw in _SIMPLE_CUES if kw in lower)
    score += min(0.35, complex_hits * 0.10)
    score -= min(0.20, simple_hits * 0.10)

    # Multi-clause / multi-constraint punctuation
    clauses = len(re.findall(r"[，,；;。？?]", text))
    score += min(0.15, clauses * 0.04)

    return round(max(0.0, min(1.0, score)), 3)


class InstructionEvolver:
    """Evolve overly simple seed instructions before generation."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        *,
        model: Optional[str] = None,
        complexity_threshold: float = 0.48,
    ):
        self.llm = llm
        self.model = model
        self.complexity_threshold = complexity_threshold

    async def maybe_evolve(
        self,
        instruction: str,
        task_type: TaskType,
        *,
        enabled: bool = True,
    ) -> EvolutionResult:
        score = estimate_complexity(instruction)
        if not enabled or score >= self.complexity_threshold:
            return EvolutionResult(
                original_instruction=instruction,
                evolved_instruction=instruction,
                was_evolved=False,
                complexity_score=score,
                strategy="skip_sufficient_complexity" if enabled else "disabled",
            )

        strategies = _STRATEGIES_BY_TYPE.get(task_type, _STRATEGIES_BY_TYPE[TaskType.QA])
        strategy_name, strategy_desc = random.choice(strategies)

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个 SFT 指令进化专家（Evol-Instruct）。"
                    "你的任务是将过于笼统简单的种子问题改写为更有深度、更具体、但完全可解答的高质量单条指令。\n"
                    "要求：\n"
                    "1. 保持原始主题不变，不要偏题；\n"
                    "2. 不要要求编造虚假数据或虚构公司指标；\n"
                    "3. 长度控制在 30-120 字之间，自然像真实高质量用户提问；\n"
                    '4. 仅输出 JSON：{"evolved_instruction": "..."}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"原始指令：{instruction}\n"
                    f"任务类型：{task_type.value}\n"
                    f"进化方向：{strategy_desc}"
                ),
            },
        ]

        try:
            data, _ = await self.llm.complete_json(
                messages,
                model=self.model,
                temperature=0.6,
                max_tokens=512,
            )
            evolved = str(data.get("evolved_instruction", "")).strip()
            if evolved and len(evolved) >= len(instruction):
                return EvolutionResult(
                    original_instruction=instruction,
                    evolved_instruction=evolved,
                    was_evolved=True,
                    complexity_score=estimate_complexity(evolved),
                    strategy=strategy_name,
                )
        except Exception:
            pass

        return EvolutionResult(
            original_instruction=instruction,
            evolved_instruction=instruction,
            was_evolved=False,
            complexity_score=score,
            strategy="fallback_original",
        )
