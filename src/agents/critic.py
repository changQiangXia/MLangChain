"""Unified Task-Aware Critic Agent.

Separates verifiable and subjective quality signals:
- CODE tasks: runs AST + isolated subprocess sandbox + multi-tier adversarial/oracle tests
  (`functional`, `edge`, `oracle`), then combines deterministic pass-rate score caps with
  LLM semantic alignment review.
- Non-CODE tasks: evaluates against anti-slop task rubrics with structured edit guide.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from src.core.code_sandbox import (
    CodeSandbox,
    CodeTestCase,
    CodeValidationResult,
    extract_api_signature,
    extract_python_code,
)
from src.core.grading_criteria import get_rubric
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


_CHECKLIST_STATUS_SCORE = {"pass": 1.0, "partial": 0.5, "fail": 0.0}


class CriticAgent:
    """Evaluates drafts with verifiable multi-tier sandbox feedback (CODE) or anti-slop rubrics."""

    def __init__(
        self,
        llm: LLMClientProtocol,
        *,
        model: Optional[str] = None,
        sandbox: Optional[CodeSandbox] = None,
        test_generator: Optional[AdversarialTestGenerator] = None,
        enable_code_tests: bool = True,
    ):
        self.llm = llm
        self.model = model
        self.sandbox = sandbox or CodeSandbox()
        self.test_generator = test_generator or AdversarialTestGenerator(llm=llm, model=model)
        self.enable_code_tests = enable_code_tests

    @staticmethod
    def format_sandbox_summary(v: CodeValidationResult) -> str:
        lines = [
            f"- 语法检查: {'PASS' if v.syntax_valid else 'FAIL'}",
            f"- AST 安全检查: {'PASS' if v.safety_passed else 'FAIL'}",
            f"- 沙箱执行: {'PASS' if v.can_execute else 'FAIL'}",
        ]
        if v.tests_executed:
            status = "PASS" if v.tests_passed else "FAIL"
            lines.append(
                f"- 对抗/对拍单元测试: {status} ({v.tests_passed_count}/{v.tests_total}, "
                f"通过率 {v.test_pass_rate:.0%})"
            )
            for c in v.case_results:
                mark = "PASS" if c.passed else "FAIL"
                detail = f" -> {c.error}" if (not c.passed and c.error) else ""
                lines.append(f"  * [{c.tier}] {c.name}: {mark}{detail}")
        lines.append(
            f"- 代码结构: {v.function_count} 个函数, {v.class_count} 个类, {v.line_count} 行有效代码"
        )
        if v.error and not v.case_results:
            lines.append(f"- 错误信息: {v.error}")
        if v.stdout:
            lines.append(f"- 标准输出: {v.stdout[:200]}")
        return "\n".join(lines)

    @staticmethod
    def _parse_improvement_guide(raw: object) -> Optional[ImprovementGuide]:
        if not isinstance(raw, dict):
            return None
        keep = raw.get("keep") or []
        if isinstance(keep, str):
            keep = [keep] if keep.strip() else []
        add = raw.get("add") or []
        if isinstance(add, str):
            add = [add] if add.strip() else []
        fixes: list[ImprovementFix] = []
        for item in raw.get("fix") or []:
            if isinstance(item, dict):
                fixes.append(
                    ImprovementFix(
                        location=str(item.get("location", "")),
                        problem=str(item.get("problem", "")),
                        suggestion=str(item.get("suggestion", "")),
                    )
                )
        return ImprovementGuide(
            keep=[str(x) for x in keep if str(x).strip()],
            fix=fixes,
            add=[str(x) for x in add if str(x).strip()],
        )

    async def verify_code_draft(
        self,
        instruction: str,
        draft: SFTExample,
        *,
        cached_suite: Optional[List[CodeTestCase]] = None,
        cached_signature: str = "",
    ) -> Tuple[Optional[CodeValidationResult], List[CodeTestCase], str]:
        """Extract code, generate/reuse adversarial+oracle suite, and run inside sandbox."""
        code = extract_python_code(draft.output)
        if not code:
            return None, cached_suite or [], cached_signature

        sig = extract_api_signature(code)
        suite = list(cached_suite or [])

        if self.enable_code_tests and (not suite or (sig and cached_signature and sig != cached_signature)):
            suite = await self.test_generator.generate_suite(instruction, code)

        if suite:
            val = self.sandbox.validate_suite(code, suite)
        else:
            val = self.sandbox.validate(code)
        return val, suite, sig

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
            raw_status = str(entry.get("status", "pass")).strip().lower()
            status = raw_status if raw_status in _CHECKLIST_STATUS_SCORE else "partial"
            raw_sev = str(entry.get("severity", "")).strip().lower()
            if "weight" in entry:
                try:
                    weight = max(0.5, min(3.0, float(entry["weight"])))
                except (TypeError, ValueError):
                    weight = 1.0
            else:
                weight = 2.0 if raw_sev == "critical" else 1.0
            note = str(entry.get("note", "")).strip()
            items.append(ChecklistItem(criterion=criterion, status=status, weight=weight, note=note))
        return items

    @staticmethod
    def _score_from_checklist(checklist: List[ChecklistItem]) -> float:
        """Compute deterministic 0-10 score from atomic pass/partial/fail checklist items."""
        if not checklist:
            return 0.0
        total_w = sum(item.weight for item in checklist)
        earned = sum(item.weight * _CHECKLIST_STATUS_SCORE[item.status] for item in checklist)
        score = 10.0 * (earned / total_w)
        # Any critical (`weight >= 2.0`) fail caps score at 7.2 to prevent ceiling collapse
        if any(item.weight >= 2.0 and item.status == "fail" for item in checklist):
            score = min(score, 7.2)
        return round(max(0.0, min(10.0, score)), 2)

    async def critique(
        self,
        task_description: str,
        draft: SFTExample,
        task_type: TaskType,
        *,
        precomputed_validation: Optional[CodeValidationResult] = None,
        cached_suite: Optional[List[CodeTestCase]] = None,
        cached_signature: str = "",
        frozen_checklist: Optional[List[ChecklistItem]] = None,
    ) -> CritiqueResult:
        rubric = get_rubric(task_type)
        verification_passed: Optional[bool] = None
        verification_summary = ""
        hard_score_cap = 10.0
        extra_issues: list[str] = []

        if task_type == TaskType.CODE:
            val = precomputed_validation
            if val is None:
                val, _, _ = await self.verify_code_draft(
                    draft.instruction,
                    draft,
                    cached_suite=cached_suite,
                    cached_signature=cached_signature,
                )

            if val is None:
                return CritiqueResult(
                    score=2.5,
                    dimension_scores={
                        "correctness": 0.0,
                        "efficiency": 0.0,
                        "readability": 1.0,
                        "explanation": 1.5,
                    },
                    feedback="未检测到可执行的 Python 代码块。请使用 ```python ... ``` 提供完整实现。",
                    issues=["缺少可运行的 Python 代码块"],
                    improvement_guide=ImprovementGuide(
                        keep=[],
                        fix=[
                            ImprovementFix(
                                location="全文",
                                problem="缺少 Python 代码块",
                                suggestion="补充完整可运行的 ```python 代码实现并附简短复杂度说明",
                            )
                        ],
                        add=["完整 Python 实现代码"],
                    ),
                    verification_passed=False,
                    verification_summary="未提取到 Python 代码块",
                )

            verification_passed = val.passed
            verification_summary = self.format_sandbox_summary(val)

            if not val.syntax_valid or not val.safety_passed or not val.can_execute:
                hard_score_cap = 4.0
                extra_issues.append(f"沙箱执行失败: {val.error or '未知错误'}")
            elif val.tests_executed and not val.tests_passed:
                # Granular verifiable cap proportional to test pass rate (max 6.5 until 100% pass)
                hard_score_cap = min(6.5, round(4.0 + 2.5 * val.test_pass_rate, 2))
                for failed in val.failed_cases[:4]:
                    extra_issues.append(
                        f"未通过 [{failed.tier}] 单测 `{failed.name}`: {failed.error}"
                    )
                if not val.failed_cases:
                    extra_issues.append(f"自动单元测试未通过: {val.error or 'AssertionError'}")

        dim_json_hint = ", ".join(
            f'"{d.name}": <0-{d.max_score:g}>' for d in rubric.dimensions
        )
        verif_block = (
            f"\n### 客观沙箱对抗/对拍测试结果（必须严格采信）\n{verification_summary}\n"
            if verification_summary
            else ""
        )

        if frozen_checklist:
            frozen_lines = [
                f"{idx}. [{'critical' if item.weight >= 2.0 else 'standard'}] {item.criterion}"
                for idx, item in enumerate(frozen_checklist, 1)
            ]
            checklist_instruction = (
                "评审流程（固定 Checklist 复评 —— 严禁临时更换评分标准）：\n"
                "必须严格沿用以下首轮冻结的 5 条原子检查项（原样保留 criterion 与 severity），逐条重新判定 "
                "`pass`（完全无可挑剔）| `partial`（轻微瑕疵）| `fail`（明确错误或缺失）：\n"
                + "\n".join(frozen_lines)
                + "\n"
            )
        else:
            checklist_instruction = (
                "评审流程（实例级 Checklist 校验）：\n"
                "请针对当前题目与回答，拟定 5 条具体可核验的原子检查项（含 2 条 `critical` 核心项 + 3 条 `standard` 标准项），"
                "例如：核心逻辑/推导严密性、边界处理完备性、代码注释/示例与实际行为一致性、复杂度无隐性漏洞、信息密度高且无虚构数字。\n"
                "对每条仅严格判定：`pass`（完全无可挑剔）| `partial`（有轻微瑕疵、遗漏或不严谨）| `fail`（存在明确错误或缺失）。\n"
            )

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个极其严格、客观、反打分通胀的 SFT 数据质量评审专家。\n"
                    f"{rubric.render_prompt_block()}\n"
                    f"{verif_block}\n"
                    f"{checklist_instruction}"
                    "严禁因为字数长而放水；只要发现哪怕 1 处小瑕疵或注释偏差，对应检查项必须标 `partial` 或 `fail`！\n"
                    "仅输出合法 JSON，格式如下：\n"
                    "{\n"
                    '  "checklist": [\n'
                    '    {"criterion": "具体检查项", "severity": "critical|standard", "status": "pass|partial|fail", "note": "简短核验依据"}\n'
                    "  ],\n"
                    f'  "dimension_scores": {{{dim_json_hint}}},\n'
                    '  "score": <0-10 参考分>,\n'
                    '  "feedback": "简明扼要的总体评审意见",\n'
                    '  "issues": ["具体问题 1", "具体问题 2"],\n'
                    '  "improvement_guide": {\n'
                    '    "keep": ["值得保留的优点"],\n'
                    '    "fix": [{"location": "位置", "problem": "问题", "suggestion": "具体改法"}],\n'
                    '    "add": ["建议补充的关键点"]\n'
                    "  }\n"
                    "}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"原始任务：{task_description}\n"
                    f"指令：{draft.instruction}\n"
                    f"输入：{draft.input or '(无)'}\n\n"
                    f"候选回答：\n{draft.output}"
                ),
            },
        ]

        data, _ = await self.llm.complete_json(
            messages,
            model=self.model,
            temperature=0.1,
            max_tokens=2500,
        )

        checklist = self._parse_checklist(data.get("checklist"))
        raw_score = max(0.0, min(10.0, float(data.get("score", 0.0))))
        # Deterministic Python score from checklist takes precedence over subjective LLM float
        computed_score = self._score_from_checklist(checklist) if checklist else raw_score
        final_score = round(min(computed_score, hard_score_cap), 2)

        dim_scores: dict[str, float] = {}
        raw_dims = data.get("dimension_scores")
        if isinstance(raw_dims, dict):
            for k, v in raw_dims.items():
                try:
                    dim_scores[str(k)] = round(float(v), 2)
                except (TypeError, ValueError):
                    pass

        issues = [str(x) for x in (data.get("issues") or []) if str(x).strip()]
        for item in checklist:
            if item.status in {"partial", "fail"}:
                note = f"（{item.note}）" if item.note else ""
                entry = f"[{item.status.upper()}] {item.criterion}{note}"
                if entry not in issues:
                    issues.append(entry)
        for extra in extra_issues:
            if extra not in issues:
                issues.insert(0, extra)

        feedback = str(data.get("feedback", "")).strip()
        if verification_summary:
            feedback = f"{feedback}\n\n[沙箱验证]\n{verification_summary}".strip()

        return CritiqueResult(
            score=final_score,
            dimension_scores=dim_scores,
            checklist=checklist,
            feedback=feedback,
            issues=issues,
            improvement_guide=self._parse_improvement_guide(data.get("improvement_guide")),
            verification_passed=verification_passed,
            verification_summary=verification_summary,
        )
