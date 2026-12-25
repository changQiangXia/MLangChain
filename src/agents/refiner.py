"""Surgical Refiner Agent.

Applies targeted improvements guided by Critic's structured ImprovementGuide
and deterministic verification feedback, preserving verified strengths and
never corrupting Markdown/code formatting.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional

from src.llm.deepseek_client import LLMClientProtocol
from src.schemas import CritiqueResult, SFTExample, TaskType


class RefinerAgent:
    """Refines an existing SFTExample using Critic feedback and edit instructions."""

    def __init__(self, llm: LLMClientProtocol, model: Optional[str] = None):
        self.llm = llm
        self.model = model

    @staticmethod
    def _format_guide(critique: CritiqueResult) -> str:
        guide = critique.improvement_guide
        if guide is None:
            return "无结构化指南，请直接按问题列表修复。"
        parts: List[str] = []
        if guide.keep:
            parts.append("【保留优点】\n" + "\n".join(f"- {k}" for k in guide.keep))
        if guide.fix:
            fix_lines = [
                f"- [{fx.location or '指定位置'}] 问题: {fx.problem} -> 改法: {fx.suggestion}"
                for fx in guide.fix
            ]
            parts.append("【精准修复】\n" + "\n".join(fix_lines))
        if guide.add:
            parts.append("【建议补充】\n" + "\n".join(f"- {a}" for a in guide.add))
        return "\n\n".join(parts) if parts else "按问题列表精准修复。"

    async def refine(
        self,
        task_description: str,
        draft: SFTExample,
        critique: CritiqueResult,
        task_type: TaskType,
        *,
        temperature: float = 0.4,
        score_history: Optional[List[float]] = None,
    ) -> SFTExample:
        history_hint = ""
        if score_history and len(score_history) >= 2:
            trend = " -> ".join(f"{s:.1f}" for s in score_history[-3:])
            history_hint = f"\n历史评分轨迹：{trend}。请聚焦尚未解决的实质短板，避免无效微调。"

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个精准的 SFT 数据优化专家（微创式优化，不推倒重来）。\n"
                    "原则：\n"
                    "1. 保留 Critic 认可的正确内容和清晰结构；\n"
                    "2. 100% 解决 issues 与沙箱报错中的具体缺陷；\n"
                    "3. 严禁为拉高分数而注水凑字数或编造未经证实的数据；\n"
                    "4. 修改后通读全文确保前后逻辑与公式/注释一致，不因局部改写引入新的自相矛盾；\n"
                    "5. 保持指令意图一致，不要偏离原任务；\n"
                    '6. 仅输出合法 JSON：{"instruction": "...", "input": "...", "output": "..."}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"原始主题：{task_description}\n"
                    f"任务类型：{task_type.value}\n"
                    f"当前评分：{critique.score:.1f}/10{history_hint}\n\n"
                    f"=== 当前草稿 ===\n"
                    f"指令：{draft.instruction}\n"
                    f"输入：{draft.input or '(无)'}\n"
                    f"回答：\n{draft.output}\n\n"
                    f"=== 评审反馈 ===\n{critique.feedback}\n\n"
                    f"=== 问题列表 ===\n{json.dumps(critique.issues, ensure_ascii=False)}\n\n"
                    f"=== 修改指南 ===\n{self._format_guide(critique)}"
                ),
            },
        ]

        data, resp = await self.llm.complete_json(
            messages,
            model=self.model,
            temperature=temperature,
            max_tokens=4096,
        )

        new_instruction = str(data.get("instruction") or draft.instruction).strip()
        new_input = str(data.get("input") if data.get("input") is not None else draft.input).strip()
        new_output = str(data.get("output") or "").strip()
        if not new_output:
            return draft

        return SFTExample(
            instruction=new_instruction,
            input=new_input,
            output=new_output,
            system_prompt=draft.system_prompt,
            reasoning_trace=resp.reasoning_content or draft.reasoning_trace,
        )
