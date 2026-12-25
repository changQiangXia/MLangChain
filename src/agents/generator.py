"""Task-aware SFT Generator Agent with orthogonal-strategy Best-of-N sampling."""

from __future__ import annotations

import asyncio
from typing import List, Optional

from src.llm.deepseek_client import LLMClientProtocol
from src.schemas import SFTExample, TaskType

_GUIDANCE: dict[TaskType, str] = {
    TaskType.CODE: (
        "提供完整可运行的 Python 代码（放在 ```python 代码块中），含类型标注、清晰注释与边界处理，"
        "简明给出时间/空间复杂度。不要使用 os/sys/subprocess/open 等系统 I/O。"
    ),
    TaskType.REASONING: "分步严密推导，先明确符号与前提，逐步推理至结论，无跳步、无空话。",
    TaskType.GENERAL: "直击核心机制与本质权衡，结构清晰、信息密度高；严禁凑字数注水或编造统计数字。",
}

_TEMP_SCHEDULES: dict[int, list[float]] = {
    1: [0.6],
    2: [0.45, 0.85],
    3: [0.35, 0.65, 0.90],
    4: [0.30, 0.55, 0.75, 0.95],
    5: [0.25, 0.45, 0.65, 0.80, 0.95],
}

_DIVERSE_STYLES: dict[TaskType, list[str]] = {
    TaskType.CODE: [
        "策略侧重：优先清晰简洁、惯用 Pythonic 写法，善用标准库高效数据结构。",
        "策略侧重：侧重显式底层数据结构与严密边界防御（空输入、0/负数、重复更新、防原地篡改）。",
        "策略侧重：先显式梳理核心状态不变量，再写出无隐藏复杂度陷阱的高可读实现。",
    ],
    TaskType.REASONING: [
        "策略侧重：严格形式化定义符号并逐步推演，每步注明依据。",
        "策略侧重：直觉解释结合严密推导，显式说明前提失效边界。",
        "策略侧重：重点检查隐含假设与边界特例，确保推导闭环。",
    ],
    TaskType.GENERAL: [
        "策略侧重：从底层机制与数学/系统本质切入，剖析核心权衡。",
        "策略侧重：结合真实工程排障场景，讲清适用边界与失败模式。",
        "策略侧重：结构化对比相近方案异同，高密度直击本质。",
    ],
}


class GeneratorAgent:
    """Generates one or multiple diverse SFT candidates using DeepSeek."""

    def __init__(self, llm: LLMClientProtocol, model: Optional[str] = None):
        self.llm = llm
        self.model = model

    @staticmethod
    def _is_reasoner(model: Optional[str]) -> bool:
        return bool(model) and ("reasoner" in model.lower() or "r1" in model.lower())

    async def generate_one(
        self,
        instruction: str,
        task_type: TaskType,
        *,
        temperature: float = 0.6,
        style_hint: str = "",
    ) -> SFTExample:
        guidance = _GUIDANCE[task_type]
        style_block = f"\n{style_hint}" if style_hint else ""

        # Pure Markdown output for reasoner models so reasoning_content stays free of JSON chatter
        if self._is_reasoner(self.model):
            messages = [
                {"role": "system", "content": f"请直接给出高质量解答。要求：{guidance}{style_block}"},
                {"role": "user", "content": instruction},
            ]
            resp = await self.llm.complete(
                messages, model=self.model, temperature=temperature, max_tokens=4096, json_mode=False
            )
            out = resp.content.strip()
            if not out:
                raise ValueError("Reasoner 返回了空回答")
            return SFTExample(instruction=instruction.strip(), output=out, reasoning_trace=resp.reasoning_content)

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个高质量大模型微调数据（SFT）合成专家。\n"
                    f"当前任务类型：{task_type.value}。\n"
                    f"生成原则：{guidance}{style_block}\n\n"
                    '仅输出严格 JSON：{"instruction": "...", "input": "", "output": "Markdown 字符串"}'
                ),
            },
            {"role": "user", "content": f"目标指令：{instruction}"},
        ]
        data, resp = await self.llm.complete_json(
            messages, model=self.model, temperature=temperature, max_tokens=4096
        )
        out = str(data.get("output") or "").strip()
        if not out:
            raise ValueError("Generator 返回了空的 output 字段")
        return SFTExample(
            instruction=str(data.get("instruction") or instruction).strip(),
            input=str(data.get("input") or "").strip(),
            output=out,
            reasoning_trace=resp.reasoning_content,
        )

    async def generate_candidates(
        self,
        instruction: str,
        task_type: TaskType,
        *,
        n: int = 2,
    ) -> List[SFTExample]:
        n = max(1, min(5, n))
        temps = _TEMP_SCHEDULES.get(n, [0.5 + 0.1 * i for i in range(n)])
        styles = _DIVERSE_STYLES.get(task_type, []) if n > 1 else []
        results = await asyncio.gather(
            *(
                self.generate_one(
                    instruction,
                    task_type,
                    temperature=t,
                    style_hint=styles[idx % len(styles)] if styles else "",
                )
                for idx, t in enumerate(temps)
            ),
            return_exceptions=True,
        )
        candidates = [r for r in results if isinstance(r, SFTExample)]
        if not candidates:
            raise next((r for r in results if isinstance(r, Exception)), RuntimeError("生成失败"))
        return candidates
