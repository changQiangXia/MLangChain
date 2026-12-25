"""Task-aware SFT Generator Agent with Best-of-N parallel sampling."""

from __future__ import annotations

import asyncio
from typing import List, Optional

from src.llm.deepseek_client import LLMClientProtocol
from src.schemas import SFTExample, TaskType


_TASK_GUIDANCE: dict[TaskType, str] = {
    TaskType.CODE: (
        "提供完整、可直接运行的 Python 代码（放在 ```python 代码块中），"
        "包含清晰的类型标注、必要注释、边界条件处理，并简明说明核心思路与时间/空间复杂度。"
        "不要使用 os/sys/subprocess/open 等系统 I/O 或危险操作。"
    ),
    TaskType.REASONING: (
        "分步骤严密推导，先明确已知条件与符号，再逐步推理直至最终结论，"
        "确保每一步逻辑成立、计算无误，避免跳步或空洞套话。"
    ),
    TaskType.EXPLANATION: (
        "直击核心机制与本质权衡，结构清晰、信息密度高。"
        "严禁为凑字数注水，严禁编造未经证实的百分比、年份或虚构 benchmark 数据。"
    ),
    TaskType.CREATIVE: (
        "紧扣主题与风格约束，表达自然、有具体画面感与节奏感，避免机械化 AI 模板腔。"
    ),
    TaskType.QA: (
        "直接、准确、实用地回应问题，篇幅与问题复杂度匹配；不确定处如实说明，不编造事实。"
    ),
}

_TEMP_SCHEDULES: dict[int, list[float]] = {
    1: [0.6],
    2: [0.45, 0.85],
    3: [0.35, 0.65, 0.90],
    4: [0.30, 0.55, 0.75, 0.95],
    5: [0.25, 0.45, 0.65, 0.80, 0.95],
}

# Orthogonal strategy hints reduce common-mode errors across Best-of-N candidates at $0 extra cost
_DIVERSE_STYLES: dict[TaskType, list[str]] = {
    TaskType.CODE: [
        "策略侧重：优先清晰简洁、惯用 Pythonic 写法，善用标准库高效数据结构。",
        "策略侧重：侧重显式底层数据结构与严密边界防御（空输入、0/负数、重复更新、防原地篡改）。",
        "策略侧重：先在思路中显式列出核心状态不变量，再写出无隐藏复杂度陷阱的高可读实现。",
    ],
    TaskType.REASONING: [
        "策略侧重：严格形式化定义符号并逐步推演，每一步均注明依据。",
        "策略侧重：先给直觉几何/概率解释，再给出严密推导与前提失效边界。",
        "策略侧重：重点检查隐含假设与边界特例，给出无跳步的完整证明。",
    ],
    TaskType.EXPLANATION: [
        "策略侧重：从底层机制与数学/系统本质切入，剖析核心权衡。",
        "策略侧重：结合真实工程排障场景，讲清适用边界与典型失败模式。",
        "策略侧重：结构化对比相近方案的异同，直击本质不废话。",
    ],
}


class GeneratorAgent:
    """Generates one or multiple diverse SFT candidates using DeepSeek."""

    def __init__(self, llm: LLMClientProtocol, model: Optional[str] = None):
        self.llm = llm
        self.model = model

    def _build_messages(
        self,
        instruction: str,
        task_type: TaskType,
        local_context: str = "",
        style_hint: str = "",
    ) -> list[dict[str, str]]:
        guidance = _TASK_GUIDANCE.get(task_type, _TASK_GUIDANCE[TaskType.QA])
        style_block = f"\n{style_hint}" if style_hint else ""
        system_prompt = (
            "你是一个高质量大模型微调数据（SFT）合成专家。\n"
            f"当前任务类型：{task_type.value}。\n"
            f"生成原则：{guidance}{style_block}\n\n"
            "请以严格 JSON 格式返回，字段如下：\n"
            '{"instruction": "最终指令（保持或微调使其清晰）", "input": "", "output": "高质量回答（Markdown 字符串）"}\n'
            "注意：output 必须是字符串，不要嵌套对象；如无额外输入上下文，input 留空字符串。"
        )
        user_content = f"目标指令：{instruction}"
        if local_context.strip():
            user_content += (
                f"\n\n本地参考资料（请优先依据以下资料作答，不要编造资料之外的精确数字）：\n"
                f"{local_context.strip()}"
            )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]

    @staticmethod
    def _is_reasoner_model(model: Optional[str]) -> bool:
        return bool(model) and ("reasoner" in model.lower() or "r1" in model.lower())

    async def generate_one(
        self,
        instruction: str,
        task_type: TaskType,
        *,
        temperature: float = 0.6,
        local_context: str = "",
        style_hint: str = "",
    ) -> SFTExample:
        # For reasoning models (e.g. deepseek-reasoner), request direct Markdown rather than
        # a JSON wrapper so `reasoning_content` stays 100% pure domain reasoning without JSON chatter.
        if self._is_reasoner_model(self.model):
            guidance = _TASK_GUIDANCE.get(task_type, _TASK_GUIDANCE[TaskType.QA])
            style_suffix = f" {style_hint}" if style_hint else ""
            user_content = instruction
            if local_context.strip():
                user_content += f"\n\n参考资料：\n{local_context.strip()}"
            messages = [
                {"role": "system", "content": f"请直接给出高质量解答。要求：{guidance}{style_suffix}"},
                {"role": "user", "content": user_content},
            ]
            resp = await self.llm.complete(
                messages,
                model=self.model,
                temperature=temperature,
                max_tokens=4096,
                json_mode=False,
            )
            final_output = resp.content.strip()
            if not final_output:
                raise ValueError("Reasoner 返回了空回答")
            return SFTExample(
                instruction=instruction.strip(),
                input="",
                output=final_output,
                reasoning_trace=resp.reasoning_content,
            )

        messages = self._build_messages(
            instruction,
            task_type,
            local_context=local_context,
            style_hint=style_hint,
        )
        data, resp = await self.llm.complete_json(
            messages,
            model=self.model,
            temperature=temperature,
            max_tokens=4096,
        )
        final_instruction = str(data.get("instruction") or instruction).strip()
        final_input = str(data.get("input") or "").strip()
        final_output = str(data.get("output") or "").strip()
        if not final_output:
            raise ValueError("Generator 返回了空的 output 字段")

        return SFTExample(
            instruction=final_instruction,
            input=final_input,
            output=final_output,
            reasoning_trace=resp.reasoning_content,
        )

    async def generate_candidates(
        self,
        instruction: str,
        task_type: TaskType,
        *,
        n: int = 2,
        local_context: str = "",
    ) -> List[SFTExample]:
        """Generate N diverse candidates concurrently with per-call temperature & strategy hints."""
        n = max(1, min(5, n))
        temps = _TEMP_SCHEDULES.get(n, [0.5 + 0.1 * i for i in range(n)])
        styles = _DIVERSE_STYLES.get(task_type, []) if n > 1 else []
        tasks = [
            self.generate_one(
                instruction,
                task_type,
                temperature=t,
                local_context=local_context,
                style_hint=styles[idx % len(styles)] if styles else "",
            )
            for idx, t in enumerate(temps)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        candidates = [r for r in results if isinstance(r, SFTExample)]
        if not candidates:
            first_err = next((r for r in results if isinstance(r, Exception)), RuntimeError("生成失败"))
            raise first_err
        return candidates
