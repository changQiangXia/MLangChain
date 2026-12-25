"""Task-Aware Critic Agent with Frozen Atomic Checklist Scoring & Sandbox Verification.

Supports `use_checklist=True` (default, deterministic Python weighted score over 5 frozen
atomic `pass/partial/fail` items) and `use_checklist=False` (holistic 0-10 baseline mode
for controlled ablation studies).
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from src.core.code_sandbox import (
    CodeSandbox,
    CodeTestCase,
    CodeValidationResult,
    extract_interface_stub,
    extract_python_code,
)
from src.core.test_generator import AdversarialTestGenerator
from src.llm.deepseek_client import LLMClientProtocol
from src.schemas import (
    ChecklistItem,
    CritiqueResult,
    ImprovementFix,
    ImprovementGuide,
    SFTExample,
    TaskType,
)

_STATUS_VAL = {"pass": 1.0, "partial": 0.5, "fail": 0.0}

_RUBRIC_HINTS: dict[TaskType, str] = {
    TaskType.CODE: "重点审查：逻辑与边界正确性、时间/空间复杂度无隐藏陷阱、可读性、示例注释与代码行为一致。",
    TaskType.REASONING: "重点审查：最终结论正确性、推导严密无跳步、符号前提清晰、无冗余套话。",
    TaskType.GENERAL: "重点审查：技术事实准确、直击底层机制与权衡、无注水重复、严禁编造未经证实的统计数字。",
}


class CriticAgent:
    """Evaluates drafts using verifiable sandbox execution (CODE) + frozen Checklist scoring."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        *,
        model: Optional[str] = None,
        sandbox: Optional[CodeSandbox] = None,
        test_generator: Optional[AdversarialTestGenerator] = None,
        enable_code_tests: bool = True,
        use_checklist: bool = True,
    ):
        self.llm = llm
        self.model = model
        self.sandbox = sandbox or CodeSandbox()
        self.test_generator = test_generator or AdversarialTestGenerator(llm=llm, model=model)
        self.enable_code_tests = enable_code_tests
        self.use_checklist = use_checklist

    @staticmethod
    def format_sandbox_summary(v: CodeValidationResult) -> str:
        lines = [
            f"- 语法: {'PASS' if v.syntax_valid else 'FAIL'} | "
            f"AST安全: {'PASS' if v.safety_passed else 'FAIL'} | "
            f"执行: {'PASS' if v.can_execute else 'FAIL'}"
        ]
        if v.tests_executed:
            lines.append(
                f"- 黑盒对抗/对拍单测: {'PASS' if v.tests_passed else 'FAIL'} "
                f"({v.tests_passed_count}/{v.tests_total}, {v.test_pass_rate:.0%})"
            )
            for c in v.case_results:
                detail = f" -> {c.error}" if (not c.passed and c.error) else ""
                lines.append(f"  * [{c.tier}] {c.name}: {'PASS' if c.passed else 'FAIL'}{detail}")
        elif v.error:
            lines.append(f"- 错误: {v.error}")
        return "\n".join(lines)

    @staticmethod
    def _parse_guide(raw: object) -> Optional[ImprovementGuide]:
        if not isinstance(raw, dict):
            return None
        keep = raw.get("keep") or []
        add = raw.get("add") or []
        if isinstance(keep, str):
            keep = [keep]
        if isinstance(add, str):
            add = [add]
        fixes = [
            ImprovementFix(
                location=str(x.get("location", "")),
                problem=str(x.get("problem", "")),
                suggestion=str(x.get("suggestion", "")),
            )
            for x in (raw.get("fix") or [])
            if isinstance(x, dict)
        ]
        return ImprovementGuide(
            keep=[str(x) for x in keep if str(x).strip()],
            fix=fixes,
            add=[str(x) for x in add if str(x).strip()],
        )

    @staticmethod
    def _parse_checklist(raw: object) -> List[ChecklistItem]:
        if not isinstance(raw, list):
            return []
        items: List[ChecklistItem] = []
        for entry in raw[:8]:
            if not isinstance(entry, dict):
                continue
            criterion = str(entry.get("criterion", "")).strip()
            if not criterion:
                continue
            st = str(entry.get("status", "pass")).strip().lower()
            status = st if st in _STATUS_VAL else "partial"
            if "weight" in entry:
                try:
                    weight = max(0.5, min(3.0, float(entry["weight"])))
                except (TypeError, ValueError):
                    weight = 1.0
            else:
                weight = 2.0 if str(entry.get("severity", "")).strip().lower() == "critical" else 1.0
            items.append(
                ChecklistItem(criterion=criterion, status=status, weight=weight, note=str(entry.get("note", "")).strip())
            )
        return items

    @staticmethod
    def _score_from_checklist(checklist: List[ChecklistItem]) -> float:
        total_w = sum(i.weight for i in checklist)
        earned = sum(i.weight * _STATUS_VAL[i.status] for i in checklist)
        score = 10.0 * (earned / total_w) if total_w > 0 else 0.0
        if any(i.weight >= 2.0 and i.status == "fail" for i in checklist):
            score = min(score, 7.2)
        return round(max(0.0, min(10.0, score)), 2)

    async def verify_code_draft(
        self,
        instruction: str,
        draft: SFTExample,
        *,
        cached_suite: Optional[List[CodeTestCase]] = None,
        cached_stub: str = "",
    ) -> Tuple[Optional[CodeValidationResult], List[CodeTestCase], str]:
        code = extract_python_code(draft.output)
        if not code:
            return None, list(cached_suite or []), cached_stub
        stub = extract_interface_stub(code)
        suite = list(cached_suite or [])
        if self.enable_code_tests and (not suite or (stub and cached_stub and stub != cached_stub)):
            suite = await self.test_generator.generate_suite(instruction, stub or code)
        val = self.sandbox.validate(code, suite if suite else None)
        return val, suite, stub

    async def critique(
        self,
        task_description: str,
        draft: SFTExample,
        task_type: TaskType,
        *,
        precomputed_validation: Optional[CodeValidationResult] = None,
        cached_suite: Optional[List[CodeTestCase]] = None,
        cached_stub: str = "",
        frozen_checklist: Optional[List[ChecklistItem]] = None,
    ) -> CritiqueResult:
        verification_passed: Optional[bool] = None
        verification_summary = ""
        hard_cap = 10.0
        extra_issues: List[str] = []

        if task_type == TaskType.CODE and self.enable_code_tests:
            val = precomputed_validation
            if val is None:
                val, _, _ = await self.verify_code_draft(
                    draft.instruction, draft, cached_suite=cached_suite, cached_stub=cached_stub
                )
            if val is None:
                return CritiqueResult(
                    score=2.5,
                    feedback="未检测到可执行的 Python 代码块，请使用 ```python 提供完整实现。",
                    issues=["缺少 Python 代码块"],
                    verification_passed=False,
                    verification_summary="未提取到 Python 代码块",
                )
            verification_passed = val.passed
            verification_summary = self.format_sandbox_summary(val)
            if not val.syntax_valid or not val.safety_passed or not val.can_execute:
                hard_cap = 4.0
                extra_issues.append(f"沙箱执行失败: {val.error or '未知错误'}")
            elif val.tests_executed and not val.tests_passed:
                hard_cap = min(6.5, round(4.0 + 2.5 * val.test_pass_rate, 2))
                for f in val.logic_failed_cases[:4]:
                    extra_issues.append(f"未通过 [{f.tier}] 单测 `{f.name}`: {f.error}")
                if not val.logic_failed_cases and val.error:
                    extra_issues.append(f"单元测试未通过: {val.error}")

        verif_block = f"\n### 客观沙箱验证结果（必须严格采信）\n{verification_summary}\n" if verification_summary else ""

        if self.use_checklist:
            if frozen_checklist:
                frozen_lines = "\n".join(
                    f"{i}. [{'critical' if it.weight >= 2.0 else 'standard'}] {it.criterion}"
                    for i, it in enumerate(frozen_checklist, 1)
                )
                mode_block = (
                    "评审流程（固定 Checklist 复评 —— 严禁临时更换评分标准）：\n"
                    f"必须原样沿用以下首轮冻结检查项并逐条判定 `pass|partial|fail`：\n{frozen_lines}\n"
                )
            else:
                mode_block = (
                    "评审流程（实例级 Checklist 校验）：\n"
                    "针对本题拟定 5 条可核验原子检查项（2 条 `critical` + 3 条 `standard`），"
                    "逐条严格判定 `pass`（无可挑剔）| `partial`（轻微瑕疵/遗漏/注释偏差）| `fail`（明确错误）。\n"
                )
            schema_hint = (
                '{"checklist": [{"criterion": "...", "severity": "critical|standard", "status": "pass|partial|fail", "note": "..."}], '
                '"score": <0-10>, "feedback": "...", "issues": ["..."], '
                '"improvement_guide": {"keep": ["..."], "fix": [{"location": "...", "problem": "...", "suggestion": "..."}], "add": ["..."]}}'
            )
        else:
            mode_block = "请综合给出 0-10 分评分与简要评审意见。\n"
            schema_hint = (
                '{"score": <0-10>, "feedback": "...", "issues": ["..."], '
                '"improvement_guide": {"keep": ["..."], "fix": [{"location": "...", "problem": "...", "suggestion": "..."}], "add": ["..."]}}'
            )

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个极其严格、客观、反打分通胀的 SFT 数据质量评审专家。\n"
                    f"{_RUBRIC_HINTS[task_type]}\n{verif_block}{mode_block}"
                    f"严禁因字数长而加分或鼓励编造数字。\n仅输出合法 JSON：{schema_hint}"
                ),
            },
            {
                "role": "user",
                "content": f"题目：{task_description}\n指令：{draft.instruction}\n\n候选回答：\n{draft.output}",
            },
        ]
        data, _ = await self.llm.complete_json(messages, model=self.model, temperature=0.1, max_tokens=2500)

        checklist = self._parse_checklist(data.get("checklist")) if self.use_checklist else []
        raw_score = max(0.0, min(10.0, float(data.get("score", 0.0))))
        base_score = self._score_from_checklist(checklist) if checklist else raw_score
        final_score = round(min(base_score, hard_cap), 2)

        issues = [str(x) for x in (data.get("issues") or []) if str(x).strip()]
        for it in checklist:
            if it.status in {"partial", "fail"}:
                entry = f"[{it.status.upper()}] {it.criterion}" + (f"（{it.note}）" if it.note else "")
                if entry not in issues:
                    issues.append(entry)
        for ex in extra_issues:
            if ex not in issues:
                issues.insert(0, ex)

        feedback = str(data.get("feedback", "")).strip()
        if verification_summary:
            feedback = f"{feedback}\n\n[沙箱验证]\n{verification_summary}".strip()

        return CritiqueResult(
            score=final_score,
            checklist=checklist,
            feedback=feedback,
            issues=issues,
            improvement_guide=self._parse_guide(data.get("improvement_guide")),
            verification_passed=verification_passed,
            verification_summary=verification_summary,
        )
