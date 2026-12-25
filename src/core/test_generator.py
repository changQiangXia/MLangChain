"""Black-Box Adversarial & Differential Oracle Test Generator for CODE verification.

Strictly receives ONLY the public API stub (never a candidate's implementation body) so
generated tests cannot leak or overfit to one candidate's private attributes or optional dunders.

Generates 3 explicit tiers:
- `functional`: core requirement assertions
- `edge`: boundary / degenerate / non-mutation cases
- `oracle`: differential testing against a concise naive brute-force reference across
  deterministic pseudo-random inputs (`random.Random(42)`)
"""

from __future__ import annotations

from typing import List, Literal, Optional, Sequence

from src.core.code_sandbox import CodeTestCase, TestTier, extract_interface_stub
from src.llm.deepseek_client import LLMClientProtocol


_VALID_TIERS = {"functional", "edge", "oracle"}
AuditVerdict = Literal["test_bug", "common_bug"]


class AdversarialTestGenerator:
    """Produces black-box adversarial edge-case and differential-oracle tests."""

    def __init__(self, llm: LLMClientProtocol, *, model: Optional[str] = None):
        self.llm = llm
        self.model = model

    async def generate_suite(self, instruction: str, code_or_stub: str) -> List[CodeTestCase]:
        """Generate 4-6 black-box test cases using ONLY the extracted public API stub."""
        # Always strip implementation details into a pure black-box stub
        interface_stub = extract_interface_stub(code_or_stub) or code_or_stub[:600]

        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个严格遵循黑盒规范的 Python 算法与工程测试工程师，擅长编写对抗性与暴力对拍测试。\n"
                    "根据用户题目和下方给出的【公开接口签名存根】，编写 4-6 个相互独立的黑盒测试用例，必须覆盖三层：\n"
                    "1. `functional`（1-2 个）：验证核心功能正确性；\n"
                    "2. `edge`（2 个）：专攻题目明确要求或通用边界条件（空输入、单元素、全重复、负数/0、capacity=0/1、重复更新、不原地破坏输入等）；\n"
                    "3. `oracle`（1-2 个）：**暴力对拍（Differential Oracle）**——在测试函数内写几行朴素暴力参考实现，用固定种子 `random.Random(42)` 生成 15-30 组小规模随机操作/数组与候选实现逐一 `assert` 对比！\n\n"
                    "严格黑盒约束（违反会导致误杀正确实现）：\n"
                    "- **严禁**调用公开接口签名存根中未声明的任何方法或运算符（例如未声明 `__len__` 就严禁调用 `len(obj)`，未声明 `__contains__` 就严禁使用 `k in obj`，严禁访问任何 `_xxx` 私有属性）；\n"
                    "- **严禁**断言题目未明确要求的异常类型（例如题目未规定 `capacity < 0` 必须抛 `ValueError` 时，不要断言必须抛异常）；\n"
                    "- **严禁**心算超长状态转移序列（超过 5 步的状态机/缓存测试，请用几行朴素字典/列表参考实现自动算期望值，杜绝测试本身算错期望）；\n"
                    "- 每条 `assert` 必须附带简短诊断信息（如 `assert got == exp, f'got={got}, exp={exp}'`）；\n"
                    "- 直接调用公开接口，不要重复定义被测函数/类；\n"
                    "- 禁止导入 os/sys/subprocess/open/socket 等危险模块（允许 random、math、collections、itertools、heapq、bisect）；\n"
                    "- 每个用例 `code` 是可直接放入函数体执行的合法 Python 语句（不要写外层 `def test_...`），执行时间 <0.5s；\n"
                    "- 仅输出合法 JSON：\n"
                    '{"cases": [{"name": "用例名", "tier": "functional|edge|oracle", "code": "assert ..."}]}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"题目：{instruction}\n\n"
                    f"公开接口签名存根（黑盒，仅允许调用以下公开接口）：\n```python\n{interface_stub}\n```"
                ),
            },
        ]

        try:
            data, _ = await self.llm.complete_json(
                messages,
                model=self.model,
                temperature=0.0,
                max_tokens=3000,
            )
        except Exception:
            return []

        raw_cases = data.get("cases")
        if not isinstance(raw_cases, list):
            fallback = str(data.get("test_code", "")).strip()
            if fallback:
                return [CodeTestCase(name="unit_tests", tier="functional", code=fallback)]
            return []

        suite: List[CodeTestCase] = []
        for idx, item in enumerate(raw_cases[:8], 1):
            if not isinstance(item, dict):
                continue
            code = str(item.get("code", "")).strip()
            if not code:
                continue
            name = str(item.get("name") or f"case_{idx}").strip()[:60]
            raw_tier = str(item.get("tier", "functional")).strip().lower()
            tier: TestTier = raw_tier if raw_tier in _VALID_TIERS else "functional"  # type: ignore[assignment]
            suite.append(CodeTestCase(name=name, tier=tier, code=code))

        return suite

    async def audit_unanimous_failure(
        self,
        instruction: str,
        interface_stub: str,
        failed_case: CodeTestCase,
        candidate_errors: Sequence[str],
    ) -> tuple[AuditVerdict, str]:
        """On-demand TestAuditor invoked ONLY when 0/K executing candidates pass a test case.

        Distinguishes a hallucinated/ambiguous test assertion (`test_bug`) from a genuine
        common-mode bug shared by all K candidates (`common_bug`).
        """
        err_block = "\n".join(f"- 候选 {i}: {err}" for i, err in enumerate(candidate_errors, 1))
        messages = [
            {
                "role": "system",
                "content": (
                    "你是一个严格的单元测试审计专家。\n"
                    "当前有多个独立生成的正确候选代码均在同一条自动生成的测试用例上失败了（0/K 通过）。\n"
                    "请仔细核对题目要求、测试代码逻辑与候选报错，判断：\n"
                    "- `test_bug`：测试断言本身算错了期望值、违反了黑盒约束（调用了未要求的方法/异常）、或对题意存在歧义；\n"
                    "- `common_bug`：测试逻辑完全正确，确实是所有候选都遗漏了同一个题目明确要求的核心/边界逻辑。\n"
                    '仅输出 JSON：{"verdict": "test_bug"|"common_bug", "reason": "简明依据"}'
                ),
            },
            {
                "role": "user",
                "content": (
                    f"题目：{instruction}\n\n"
                    f"公开接口存根：\n```python\n{interface_stub}\n```\n\n"
                    f"全败测试用例 [{failed_case.tier}] `{failed_case.name}`：\n"
                    f"```python\n{failed_case.code}\n```\n\n"
                    f"各独立候选实际报错：\n{err_block}"
                ),
            },
        ]
        try:
            data, _ = await self.llm.complete_json(
                messages,
                model=self.model,
                temperature=0.0,
                max_tokens=512,
            )
            verdict = str(data.get("verdict", "test_bug")).strip().lower()
            reason = str(data.get("reason", "")).strip()
            if verdict == "common_bug":
                return "common_bug", reason
            return "test_bug", reason
        except Exception:
            return "test_bug", "测试审计异常，保守隔离"
