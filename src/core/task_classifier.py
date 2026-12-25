"""Zero-LLM-cost deterministic task classifier (CODE / REASONING / GENERAL)."""

from __future__ import annotations

import re
from src.schemas import TaskType

_CODE_RE = re.compile(
    r"(写一个|编写|实现一个|用\s*python|python\s*实现|代码实现|写一段.*代码|"
    r"修复.*bug|重构.*代码|write\s+a\s+.*(function|class|script|program|code)|"
    r"implement\s+.*in\s+python|```(?:python|py))",
    re.IGNORECASE,
)

_REASONING_RE = re.compile(
    r"(证明|推导|求解|计算|逻辑推理|数学|概率|期望|方程|最优解|"
    r"prove\b|derive\b|solve\b|calculate\b|step\s+by\s+step)",
    re.IGNORECASE,
)


def classify_task(instruction: str) -> TaskType:
    """Classify instruction into CODE, REASONING, or GENERAL with 0 API calls."""
    if _CODE_RE.search(instruction):
        return TaskType.CODE
    if _REASONING_RE.search(instruction):
        return TaskType.REASONING
    return TaskType.GENERAL
