"""Fast, deterministic-first task classifier with optional LLM tie-breaker."""

from __future__ import annotations

import re
from typing import Optional
from pydantic import BaseModel, Field

from src.llm.deepseek_client import LLMClientProtocol
from src.schemas import TaskType


class TaskClassification(BaseModel):
    task_type: TaskType
    confidence: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""


class TaskClassifier:
    """Classify seed instructions into task types without wasting LLM calls on obvious cases."""

    # High-precision intent patterns (ordered by specificity)
    _PATTERNS: dict[TaskType, list[re.Pattern[str]]] = {
        TaskType.CODE: [
            re.compile(
                r"(写一个|编写|实现一个|用\s*python|python\s*实现|代码实现|写一段.*代码|"
                r"修复.*bug|重构.*代码|write\s+a\s+.*(function|class|script|program|code)|"
                r"implement\s+.*in\s+python|debug\s+the\s+following\s+code)",
                re.IGNORECASE,
            ),
            re.compile(r"```(python|py|cpp|java|js|rust|go)", re.IGNORECASE),
        ],
        TaskType.REASONING: [
            re.compile(
                r"(证明|推导|求解|计算|一步步|逻辑推理|数学|概率|期望|方程|最优解|"
                r"时间复杂度.*分析|prove\b|derive\b|solve\b|calculate\b|step\s+by\s+step)",
                re.IGNORECASE,
            ),
        ],
        TaskType.CREATIVE: [
            re.compile(
                r"(写一篇|创作|故事|诗歌|散文|演讲稿|文案|广告语|改写风格|扮演|"
                r"write\s+a\s+(story|poem|essay|speech)|creative\s+writing)",
                re.IGNORECASE,
            ),
        ],
        TaskType.EXPLANATION: [
            re.compile(
                r"(什么是|解释|原理|机制|区别|对比|优缺点|概念|为什么|如何工作|"
                r"详细介绍|总结.*核心|what\s+is\b|explain\b|compare\b|difference\s+between)",
                re.IGNORECASE,
            ),
        ],
    }

    def __init__(self, llm: Optional[LLMClientProtocol] = None, model: Optional[str] = None):
        self.llm = llm
        self.model = model

    def classify_deterministic(self, instruction: str) -> Optional[TaskClassification]:
        """Classify using high-precision intent patterns (0 LLM calls)."""
        scores: dict[TaskType, int] = {}
        for task_type, patterns in self._PATTERNS.items():
            hits = sum(1 for p in patterns if p.search(instruction))
            if hits > 0:
                scores[task_type] = hits

        if not scores:
            return None

        # Prefer CODE if explicitly asked to write/implement code; prefer REASONING if proof/derivation requested
        if TaskType.CODE in scores:
            return TaskClassification(
                task_type=TaskType.CODE,
                confidence=0.9,
                reasoning="匹配到明确的代码编写/实现意图",
            )
        if TaskType.REASONING in scores and re.search(r"(证明|推导|求解|prove\b|derive\b)", instruction, re.IGNORECASE):
            return TaskClassification(
                task_type=TaskType.REASONING,
                confidence=0.88,
                reasoning="匹配到明确的数学证明/推导意图",
            )

        best_type, best_hits = max(scores.items(), key=lambda kv: kv[1])
        ties = [t for t, h in scores.items() if h == best_hits]
        if len(ties) == 1:
            return TaskClassification(
                task_type=best_type,
                confidence=0.85,
                reasoning=f"规则匹配到 {best_type.value} 意图",
            )
        return None

    async def classify(self, instruction: str) -> TaskClassification:
        """Classify task type: deterministic first, LLM fallback only when ambiguous."""
        det = self.classify_deterministic(instruction)
        if det is not None:
            return det

        if self.llm is None:
            return TaskClassification(
                task_type=TaskType.QA,
                confidence=0.6,
                reasoning="无明确专项特征，归类为通用问答 (qa)",
            )

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个指令分类器。请将用户指令归类为以下五类之一："
                    "code, reasoning, explanation, creative, qa。\n"
                    '仅输出 JSON：{"task_type": "...", "confidence": 0.0-1.0, "reasoning": "..."}'
                ),
            },
            {"role": "user", "content": f"指令：{instruction}"},
        ]
        try:
            data, _ = await self.llm.complete_json(
                messages,
                model=self.model,
                temperature=0.0,
                max_tokens=256,
            )
            raw_type = str(data.get("task_type", "qa")).lower().strip()
            task_type = TaskType(raw_type) if raw_type in {t.value for t in TaskType} else TaskType.QA
            return TaskClassification(
                task_type=task_type,
                confidence=max(0.0, min(1.0, float(data.get("confidence", 0.75)))),
                reasoning=str(data.get("reasoning", "LLM 分类")),
            )
        except Exception:
            return TaskClassification(
                task_type=TaskType.QA,
                confidence=0.5,
                reasoning="分类回退到通用问答 (qa)",
            )
