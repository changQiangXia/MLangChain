"""End-to-end offline tests for the lean 4-node SynthesisWorkflow."""

import pytest

from src.graph.workflow import SynthesisWorkflow
from src.schemas import TaskType
from tests.conftest import FakeDeepSeekClient, jdump


@pytest.mark.asyncio
async def test_refiner_feeds_critic_and_never_overwritten_by_generator():
    counts = {"generate": 0, "critic": 0, "refine": 0}

    def handler(messages, meta):
        sys_prompt = messages[0]["content"]
        user_prompt = messages[1]["content"]

        if "数据（SFT）合成专家" in sys_prompt:
            counts["generate"] += 1
            return (
                jdump({"instruction": "解释反向传播的梯度消失成因", "input": "", "output": "初稿内容"}),
                "先回顾链式法则...",
            )
        if "数据质量评审专家" in sys_prompt:
            counts["critic"] += 1
            if "精修后完整内容" in user_prompt:
                return jdump({"score": 9.1, "feedback": "推导清晰完整。", "issues": []})
            return jdump(
                {
                    "score": 6.8,
                    "feedback": "缺少梯度连乘推导。",
                    "issues": ["未展开链式法则连乘公式"],
                    "improvement_guide": {
                        "keep": ["概念引入准确"],
                        "fix": [{"location": "核心原理", "problem": "过于简略", "suggestion": "补充雅可比连乘"}],
                        "add": ["Sigmoid 最大导数 0.25"],
                    },
                }
            )
        if "数据优化专家" in sys_prompt:
            counts["refine"] += 1
            return jdump(
                {
                    "instruction": "解释反向传播的梯度消失成因",
                    "input": "",
                    "output": "精修后完整内容：\n1. 链式法则\n2. Sigmoid 最大导数 0.25",
                }
            )
        raise AssertionError(sys_prompt[:60])

    wf = SynthesisWorkflow(
        FakeDeepSeekClient(handler),
        best_of_n=1,
        quality_threshold=8.5,
        max_iterations=3,
        use_checklist=False,
    )
    rec = await wf.arun("解释反向传播的梯度消失成因")

    assert rec.success is True and rec.task_type == TaskType.GENERAL
    assert counts == {"generate": 1, "critic": 2, "refine": 1}
    assert rec.score == 9.1 and rec.stopped_reason == "quality_threshold_reached"
    assert "\n1. 链式法则\n" in rec.example.output
    assert rec.example.reasoning_trace == "先回顾链式法则..."
    assert len(rec.dpo_pairs) == 1 and rec.dpo_pairs[0].source == "refinement"


@pytest.mark.asyncio
async def test_best_of_n_swap_consistency_filters_position_bias():
    def make_client(biased: bool) -> FakeDeepSeekClient:
        gen_idx = 0

        def handler(messages, meta):
            nonlocal gen_idx
            sys_prompt, user_prompt = messages[0]["content"], messages[1]["content"]
            if "数据（SFT）合成专家" in sys_prompt:
                gen_idx += 1
                return jdump({"instruction": "对比 BFS 和 DFS", "input": "", "output": "GOOD" if gen_idx == 1 else "WEAK"})
            if "成对评审专家" in sys_prompt:
                if biased:
                    return jdump({"winner": "A", "score_a": 8.5, "score_b": 7.5, "confidence": 0.9, "reasoning": "偏爱A"})
                a_part = user_prompt.split("=== 候选 B ===")[0]
                win = "A" if "GOOD" in a_part else "B"
                return jdump({"winner": win, "score_a": 9.0 if win == "A" else 7.0, "score_b": 7.0 if win == "A" else 9.0, "confidence": 0.95, "reasoning": "GOOD更准"})
            if "数据质量评审专家" in sys_prompt:
                return jdump({"score": 9.0, "feedback": "优秀", "issues": []})
            raise AssertionError(sys_prompt[:60])

        return FakeDeepSeekClient(handler)

    rec_clean = await SynthesisWorkflow(make_client(False), best_of_n=2, max_iterations=1, use_checklist=False).arun("对比 BFS 和 DFS")
    assert rec_clean.example.output == "GOOD" and len(rec_clean.dpo_pairs) == 1 and rec_clean.dpo_pairs[0].source == "best_of_n"

    rec_biased = await SynthesisWorkflow(make_client(True), best_of_n=2, max_iterations=1, use_checklist=False).arun("对比 BFS 和 DFS")
    assert len(rec_biased.dpo_pairs) == 0


@pytest.mark.asyncio
async def test_execution_guided_best_of_n_picks_passing_code_and_emits_verifiable_dpo():
    gen_idx = 0
    judge_calls = 0

    def handler(messages, meta):
        nonlocal gen_idx, judge_calls
        sys_prompt = messages[0]["content"]
        if "数据（SFT）合成专家" in sys_prompt:
            gen_idx += 1
            if gen_idx == 1:
                return jdump(
                    {
                        "instruction": "用 Python 实现 count_inversions(nums)",
                        "input": "",
                        "output": "```python\ndef count_inversions(nums):\n    return sum(1 for i in range(len(nums)) for j in range(i+1, len(nums)) if nums[i] > nums[j])\n```",
                    }
                )
            return jdump(
                {
                    "instruction": "用 Python 实现 count_inversions(nums)",
                    "input": "",
                    "output": "```python\ndef count_inversions(nums):\n    assert len(nums) > 0\n    return sum(1 for i in range(len(nums)) for j in range(i+1, len(nums)) if nums[i] >= nums[j])\n```",
                }
            )
        if "黑盒规范" in sys_prompt:
            return jdump(
                {
                    "cases": [
                        {"name": "basic", "tier": "functional", "code": "assert count_inversions([3, 1, 2]) == 2"},
                        {"name": "empty", "tier": "edge", "code": "assert count_inversions([]) == 0"},
                        {"name": "dup", "tier": "oracle", "code": "assert count_inversions([2, 2, 1]) == 2"},
                    ]
                }
            )
        if "成对评审专家" in sys_prompt:
            judge_calls += 1
            return jdump({"winner": "A", "score_a": 9.0, "score_b": 7.0, "confidence": 0.9, "reasoning": ""})
        if "数据质量评审专家" in sys_prompt:
            return jdump({"score": 9.5, "feedback": "正确", "issues": []})
        raise AssertionError(sys_prompt[:60])

    rec = await SynthesisWorkflow(FakeDeepSeekClient(handler), best_of_n=2, max_iterations=2, use_checklist=False).arun(
        "用 Python 实现 count_inversions(nums)"
    )
    assert rec.success is True and judge_calls == 0
    assert rec.iteration_history[0]["tests_passed_count"] == 3
    assert len(rec.dpo_pairs) == 1 and rec.dpo_pairs[0].source == "execution_verified"


@pytest.mark.asyncio
async def test_interface_mismatch_never_emits_false_execution_verified_dpo():
    gen_idx = 0
    test_prompts: list[str] = []

    def handler(messages, meta):
        nonlocal gen_idx
        sys_prompt, user_prompt = messages[0]["content"], messages[1]["content"]
        if "数据（SFT）合成专家" in sys_prompt:
            gen_idx += 1
            extra = "\n    def __len__(self): return 1" if gen_idx == 1 else ""
            return jdump({"instruction": "用 Python 实现 Box", "input": "", "output": f"```python\nclass Box:\n    def __init__(self, v): self._v = v\n    def get(self): return self._v{extra}\n```"})
        if "黑盒规范" in sys_prompt:
            test_prompts.append(user_prompt)
            return jdump({"cases": [{"name": "core", "tier": "functional", "code": "assert Box(5).get() == 5"}, {"name": "bad_len", "tier": "edge", "code": "assert len(Box(5)) == 1"}]})
        if "成对评审专家" in sys_prompt:
            return jdump({"winner": "A", "score_a": 8.5, "score_b": 8.4, "confidence": 0.6, "reasoning": "接近"})
        if "数据质量评审专家" in sys_prompt:
            return jdump({"score": 9.0, "feedback": "正确", "issues": []})
        raise AssertionError(sys_prompt[:60])

    rec = await SynthesisWorkflow(FakeDeepSeekClient(handler), best_of_n=2, max_iterations=1, use_checklist=False, enable_swap_check=False).arun("用 Python 实现 Box")
    assert test_prompts and "__len__" not in test_prompts[0] and "_v" not in test_prompts[0]
    assert all(p.source != "execution_verified" for p in rec.dpo_pairs)


@pytest.mark.asyncio
async def test_test_auditor_distinguishes_test_bug_vs_common_bug():
    async def _run(verdict: str, cand_body: str, fixed_body: str):
        gen_idx = 0

        def handler(messages, meta):
            nonlocal gen_idx
            sys_prompt = messages[0]["content"]
            if "数据（SFT）合成专家" in sys_prompt:
                gen_idx += 1
                return jdump({"instruction": "用 Python 实现 f(xs)", "input": "", "output": f"```python\ndef f(xs):\n    # v{gen_idx}\n    {cand_body}\n```"})
            if "黑盒规范" in sys_prompt:
                return jdump({"cases": [{"name": "ok", "tier": "functional", "code": "assert f([1, 5]) == 5"}, {"name": "edge_zero", "tier": "edge", "code": "assert f([]) is None"}]})
            if "单元测试审计专家" in sys_prompt:
                return jdump({"verdict": verdict, "reason": "审计结果"})
            if "成对评审专家" in sys_prompt:
                return jdump({"winner": "A", "score_a": 8.0, "score_b": 8.0, "confidence": 0.5, "reasoning": "平"})
            if "数据质量评审专家" in sys_prompt:
                return jdump({"score": 9.4, "feedback": "评完", "issues": []})
            if "数据优化专家" in sys_prompt:
                return jdump({"instruction": "用 Python 实现 f(xs)", "input": "", "output": f"```python\ndef f(xs):\n    {fixed_body}\n```"})
            raise AssertionError(sys_prompt[:60])

        return await SynthesisWorkflow(
            FakeDeepSeekClient(handler), best_of_n=2, max_iterations=2, use_checklist=False, enable_swap_check=False
        ).arun("用 Python 实现 f(xs)")

    # Case A: test_bug -> quarantined, passes on iter 1
    r_tb = await _run("test_bug", "return max(xs)", "return max(xs)")
    assert r_tb.iterations == 1 and r_tb.iteration_history[0]["tests_total"] == 1 and r_tb.score == 9.4

    # Case B: common_bug -> retained, iter 1 capped, Refiner fixes on iter 2!
    r_cb = await _run("common_bug", "return max(xs)", "return max(xs) if xs else None")
    assert r_cb.iteration_history[0]["verification_passed"] is False and r_cb.iteration_history[0]["score"] <= 5.5
    assert r_cb.iteration_history[1]["verification_passed"] is True and r_cb.score == 9.4


@pytest.mark.asyncio
async def test_frozen_checklist_diverse_styles_and_synced_rollback():
    gen_prompts: list[str] = []
    critic_prompts: list[str] = []
    refiner_prompts: list[str] = []
    critic_round = 0

    def handler(messages, meta):
        nonlocal critic_round
        sys_prompt, user_prompt = messages[0]["content"], messages[1]["content"]
        if "数据（SFT）合成专家" in sys_prompt:
            gen_prompts.append(sys_prompt)
            return jdump({"instruction": "解释 FlashAttention 分块原理", "input": "", "output": f"初稿V1-{len(gen_prompts)}"})
        if "成对评审专家" in sys_prompt:
            return jdump({"winner": "A", "score_a": 8.0, "score_b": 7.8, "confidence": 0.6, "reasoning": "A好"})
        if "数据质量评审专家" in sys_prompt:
            critic_round += 1
            critic_prompts.append(sys_prompt)
            if critic_round == 1:
                return jdump({
                    "checklist": [
                        {"criterion": "区分 HBM 与 SRAM", "severity": "critical", "status": "pass", "note": "好"},
                        {"criterion": "online softmax 公式", "severity": "critical", "status": "partial", "note": "缺缩放"},
                        {"criterion": "重计算权衡", "severity": "standard", "status": "pass", "note": "好"},
                    ],
                    "score": 10.0,  # Inflated! Deterministic checklist overrides to (2+1+1)/5 * 10 = 8.0
                    "feedback": "V1反馈",
                    "issues": ["V1_ONLY_ISSUE"],
                })
            if critic_round == 2:
                return jdump({
                    "checklist": [
                        {"criterion": "区分 HBM 与 SRAM", "severity": "critical", "status": "fail", "note": "丢了"},
                        {"criterion": "online softmax 公式", "severity": "critical", "status": "fail", "note": "错"},
                        {"criterion": "重计算权衡", "severity": "standard", "status": "pass", "note": "好"},
                    ],
                    "score": 9.0,
                    "feedback": "V2退化",
                    "issues": ["V2_DISCARDED"],
                })
            return jdump({
                "checklist": [
                    {"criterion": "区分 HBM 与 SRAM", "severity": "critical", "status": "pass", "note": "好"},
                    {"criterion": "online softmax 公式", "severity": "critical", "status": "pass", "note": "全"},
                    {"criterion": "重计算权衡", "severity": "standard", "status": "pass", "note": "好"},
                ],
                "score": 9.5,
                "feedback": "V3达标",
                "issues": [],
            })
        if "数据优化专家" in sys_prompt:
            refiner_prompts.append(user_prompt)
            return jdump({"instruction": "解释 FlashAttention 分块原理", "input": "", "output": "退化V2" if len(refiner_prompts) == 1 else "完美V3"})
        raise AssertionError(sys_prompt[:60])

    rec = await SynthesisWorkflow(
        FakeDeepSeekClient(handler), best_of_n=3, quality_threshold=9.0, max_iterations=3, use_checklist=True, enable_swap_check=False
    ).arun("解释 FlashAttention 分块原理")

    # 1. Diverse orthogonal styles sent to all 3 candidates
    assert len(set(gen_prompts)) == 3 and all("策略侧重：" in p for p in gen_prompts)
    # 2. Deterministic Checklist overrode inflated 10.0 -> 8.0
    assert rec.iteration_history[0]["score"] == 8.0
    # 3. Iteration 2 & 3 Critics received frozen Checklist criteria
    assert "固定 Checklist 复评" in critic_prompts[1] and "online softmax 公式" in critic_prompts[1]
    # 4. After V2 rollback, Iteration 3 Refiner received V1 draft + V1 critique (not V2!)
    assert "初稿V1-1" in refiner_prompts[1] and "V1_ONLY_ISSUE" in refiner_prompts[1] and "V2_DISCARDED" not in refiner_prompts[1]
    assert rec.score == 10.0 and any(p.source == "refinement" for p in rec.dpo_pairs)
