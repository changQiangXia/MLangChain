"""End-to-end offline tests for SynthesisWorkflow verifying all critical architectural fixes."""

import pytest

from src.graph.workflow import SynthesisWorkflow
from src.schemas import TaskType
from tests.conftest import FakeDeepSeekClient, jdump


@pytest.mark.asyncio
async def test_refiner_feeds_critic_and_never_overwritten_by_generator():
    """Regression test for the critical v2 bug where refiner routed back to generator."""
    counts = {"generate": 0, "critic": 0, "refine": 0}

    def handler(messages, meta):
        sys_prompt = messages[0]["content"]
        user_prompt = messages[1]["content"]

        if "指令进化专家" in sys_prompt:
            return jdump({"evolved_instruction": "深入解释反向传播算法中的链式法则及梯度消失成因"})

        if "数据（SFT）合成专家" in sys_prompt:
            counts["generate"] += 1
            return (
                jdump(
                    {
                        "instruction": "深入解释反向传播算法中的链式法则及梯度消失成因",
                        "input": "",
                        "output": "初稿内容（较简略）",
                    }
                ),
                "先回顾链式法则...",
            )

        if "数据质量评审专家" in sys_prompt:
            counts["critic"] += 1
            if "精修后完整内容" in user_prompt:
                return jdump(
                    {
                        "score": 9.1,
                        "dimension_scores": {"accuracy": 3.3, "depth": 2.8, "clarity": 1.8, "conciseness": 1.2},
                        "feedback": "推导清晰完整。",
                        "issues": [],
                    }
                )
            return jdump(
                {
                    "score": 6.8,
                    "dimension_scores": {"accuracy": 2.5, "depth": 1.8, "clarity": 1.5, "conciseness": 1.0},
                    "feedback": "缺少梯度连乘导致消失的推导。",
                    "issues": ["未展开链式法则连乘公式"],
                    "improvement_guide": {
                        "keep": ["概念引入准确"],
                        "fix": [{"location": "核心原理", "problem": "过于简略", "suggestion": "补充雅可比矩阵连乘解释"}],
                        "add": ["Sigmoid 导数最大值 0.25 的直觉说明"],
                    },
                }
            )

        if "数据优化专家" in sys_prompt:
            counts["refine"] += 1
            return jdump(
                {
                    "instruction": "深入解释反向传播算法中的链式法则及梯度消失成因",
                    "input": "",
                    "output": "精修后完整内容：\n1. 链式法则\n2. 雅可比连乘与 Sigmoid 最大导数 0.25",
                }
            )

        raise AssertionError(f"Unexpected prompt: {sys_prompt[:60]}")

    client = FakeDeepSeekClient(handler)
    wf = SynthesisWorkflow(
        client,
        best_of_n=1,
        quality_threshold=8.5,
        max_iterations=3,
        enable_evolution=True,
    )
    rec = await wf.arun("什么是反向传播")

    assert rec.success is True
    assert rec.task_type == TaskType.EXPLANATION
    assert rec.evolved_task != "什么是反向传播"
    assert counts["generate"] == 1  # Generator ran ONCE, never overwrote Refiner!
    assert counts["refine"] == 1
    assert counts["critic"] == 2
    assert rec.score == 9.1
    assert rec.stopped_reason == "quality_threshold_reached"
    assert "精修后完整内容" in rec.example.output
    # Newlines preserved intact (no literal \\n corruption)
    assert "\n1. 链式法则\n" in rec.example.output
    # Reasoning trace preserved from deepseek-reasoner-style response
    assert rec.example.reasoning_trace == "先回顾链式法则..."
    # Refinement improvement automatically harvested a DPO pair!
    assert len(rec.dpo_pairs) == 1
    assert rec.dpo_pairs[0].source == "refinement"
    assert rec.dpo_pairs[0].score_margin == pytest.approx(2.3, abs=1e-3)


@pytest.mark.asyncio
async def test_monotonic_best_draft_rollback_on_degradation():
    """If refinement degrades score, finalize MUST return the earlier best_draft."""
    critic_round = 0

    def handler(messages, meta):
        nonlocal critic_round
        sys_prompt = messages[0]["content"]
        if "数据（SFT）合成专家" in sys_prompt:
            return jdump({"instruction": "解释梯度裁剪", "input": "", "output": "版本V1-较优质"})
        if "数据质量评审专家" in sys_prompt:
            critic_round += 1
            if critic_round == 1:
                return jdump({"score": 8.0, "feedback": "还不错，可再提升", "issues": ["可补一个例子"]})
            return jdump({"score": 6.0, "feedback": "改坏了", "issues": ["偏题"]})
        if "数据优化专家" in sys_prompt:
            return jdump({"instruction": "解释梯度裁剪", "input": "", "output": "版本V2-改坏了"})
        raise AssertionError(sys_prompt[:60])

    client = FakeDeepSeekClient(handler)
    wf = SynthesisWorkflow(
        client,
        best_of_n=1,
        quality_threshold=8.8,
        max_iterations=2,
        enable_evolution=False,
    )
    rec = await wf.arun("解释梯度裁剪")

    assert rec.success is True
    assert rec.score == 8.0
    assert rec.example.output == "版本V1-较优质"
    assert rec.iteration_history[1]["rolled_back"] is True


@pytest.mark.asyncio
async def test_best_of_n_swap_consistency_filters_position_bias():
    """Consistent A/B swap harvests DPO pair; position-biased judge does not."""
    gen_idx = 0

    def make_client(biased: bool) -> FakeDeepSeekClient:
        nonlocal gen_idx
        gen_idx = 0

        def handler(messages, meta):
            nonlocal gen_idx
            sys_prompt = messages[0]["content"]
            user_prompt = messages[1]["content"]
            if "数据（SFT）合成专家" in sys_prompt:
                gen_idx += 1
                txt = "回答GOOD-精准深刻" if gen_idx == 1 else "回答WEAK-泛泛而谈"
                return jdump({"instruction": "对比 BFS 和 DFS", "input": "", "output": txt})
            if "成对评审专家" in sys_prompt:
                if biased:
                    # Always picks whichever candidate appears first ("A") -> pure position bias!
                    return jdump({"winner": "A", "score_a": 8.5, "score_b": 7.5, "confidence": 0.9, "reasoning": "偏爱A"})
                # Unbiased: picks whichever slot contains GOOD
                a_section = user_prompt.split("=== 候选 B ===")[0]
                if "GOOD" in a_section:
                    return jdump({"winner": "A", "score_a": 9.0, "score_b": 7.0, "confidence": 0.95, "reasoning": "GOOD更准确"})
                return jdump({"winner": "B", "score_a": 7.0, "score_b": 9.0, "confidence": 0.95, "reasoning": "GOOD更准确"})
            if "数据质量评审专家" in sys_prompt:
                return jdump({"score": 9.0, "feedback": "优秀", "issues": []})
            raise AssertionError(sys_prompt[:60])

        return FakeDeepSeekClient(handler)

    # 1. Unbiased judge -> harvests clean Best-of-N DPO pair
    wf_clean = SynthesisWorkflow(
        make_client(biased=False),
        best_of_n=2,
        quality_threshold=8.5,
        max_iterations=2,
        enable_evolution=False,
        enable_swap_check=True,
    )
    rec_clean = await wf_clean.arun("对比 BFS 和 DFS")
    assert rec_clean.example.output == "回答GOOD-精准深刻"
    assert len(rec_clean.dpo_pairs) == 1
    assert rec_clean.dpo_pairs[0].source == "best_of_n"

    # 2. Position-biased judge -> detected by swap check, NO noisy DPO pair emitted
    wf_biased = SynthesisWorkflow(
        make_client(biased=True),
        best_of_n=2,
        quality_threshold=8.5,
        max_iterations=2,
        enable_evolution=False,
        enable_swap_check=True,
    )
    rec_biased = await wf_biased.arun("对比 BFS 和 DFS")
    assert len(rec_biased.dpo_pairs) == 0


@pytest.mark.asyncio
async def test_code_task_verifiable_sandbox_caps_buggy_code_and_refiner_fixes_it():
    """CODE Critic executes real unit tests in sandbox; buggy code is capped <= 6.0 and repaired."""

    def handler(messages, meta):
        sys_prompt = messages[0]["content"]
        user_prompt = messages[1]["content"]

        if "数据（SFT）合成专家" in sys_prompt:
            # First draft has off-by-one bug!
            return jdump(
                {
                    "instruction": "用 Python 实现二分查找 binary_search(nums, target)",
                    "input": "",
                    "output": (
                        "```python\n"
                        "def binary_search(nums: list[int], target: int) -> int:\n"
                        "    return -1  # 偷懒空壳实现\n"
                        "```"
                    ),
                }
            )
        if "对抗性与暴力对拍测试" in sys_prompt:
            return jdump(
                {
                    "cases": [
                        {"name": "basic_hit", "tier": "functional", "code": "assert binary_search([1, 3, 5, 7], 5) == 2"},
                        {"name": "empty_edge", "tier": "edge", "code": "assert binary_search([], 1) == -1"},
                        {
                            "name": "oracle_random",
                            "tier": "oracle",
                            "code": (
                                "import random\n"
                                "rng = random.Random(42)\n"
                                "for _ in range(10):\n"
                                "    arr = sorted(rng.sample(range(-20, 30), 10))\n"
                                "    for t in [arr[0], arr[-1], arr[5], 999]:\n"
                                "        exp = arr.index(t) if t in arr else -1\n"
                                "        assert binary_search(arr, t) == exp\n"
                            ),
                        },
                    ]
                }
            )
        if "数据质量评审专家" in sys_prompt:
            # Even if LLM tries to give 9.5, sandbox failure MUST cap it!
            return jdump(
                {
                    "score": 9.2,
                    "feedback": "代码结构清晰。",
                    "issues": [],
                    "improvement_guide": {
                        "keep": [],
                        "fix": [{"location": "binary_search", "problem": "未真正实现二分", "suggestion": "实现左右指针二分查找"}],
                        "add": [],
                    },
                }
            )
        if "数据优化专家" in sys_prompt:
            return jdump(
                {
                    "instruction": "用 Python 实现二分查找 binary_search(nums, target)",
                    "input": "",
                    "output": (
                        "```python\n"
                        "def binary_search(nums: list[int], target: int) -> int:\n"
                        "    left, right = 0, len(nums) - 1\n"
                        "    while left <= right:\n"
                        "        mid = (left + right) // 2\n"
                        "        if nums[mid] == target:\n"
                        "            return mid\n"
                        "        if nums[mid] < target:\n"
                        "            left = mid + 1\n"
                        "        else:\n"
                        "            right = mid - 1\n"
                        "    return -1\n"
                        "```\n时间复杂度 O(log n)，空间复杂度 O(1)。"
                    ),
                }
            )
        raise AssertionError(sys_prompt[:60])

    client = FakeDeepSeekClient(handler)
    wf = SynthesisWorkflow(
        client,
        best_of_n=1,
        quality_threshold=8.5,
        max_iterations=3,
        enable_evolution=False,
        enable_code_tests=True,
    )
    rec = await wf.arun("用 Python 实现二分查找 binary_search(nums, target)")

    assert rec.task_type == TaskType.CODE
    # Iteration 1 failed unit test assertion -> hard capped at <= 6.0 despite LLM returning 9.2!
    assert rec.iteration_history[0]["verification_passed"] is False
    assert rec.iteration_history[0]["score"] <= 6.0
    # Iteration 2 fixed by Refiner -> real sandbox unit tests pass!
    assert rec.iteration_history[1]["verification_passed"] is True
    assert rec.score == 9.2
    assert rec.iterations == 2
    assert len(rec.dpo_pairs) == 1
    assert rec.dpo_pairs[0].source == "refinement"


@pytest.mark.asyncio
async def test_execution_guided_best_of_n_picks_passing_code_without_judge_and_emits_verifiable_dpo():
    """CODE Best-of-N runs adversarial+oracle tests on ALL candidates first.

    When Candidate A passes 3/3 and Candidate B fails edge+oracle (1/3):
    - Winner A is chosen objectively with ZERO PairwiseJudge calls.
    - Emits a ground-truth `execution_verified` DPO pair.
    """
    gen_idx = 0
    judge_calls = 0

    def handler(messages, meta):
        nonlocal gen_idx, judge_calls
        sys_prompt = messages[0]["content"]

        if "数据（SFT）合成专家" in sys_prompt:
            gen_idx += 1
            if gen_idx == 1:
                # Candidate 1: correct implementation passing all tiers
                return jdump(
                    {
                        "instruction": "用 Python 实现函数 count_inversions(nums) 统计逆序对",
                        "input": "",
                        "output": (
                            "```python\n"
                            "def count_inversions(nums: list[int]) -> int:\n"
                            "    arr = list(nums)\n"
                            "    def sort_count(a):\n"
                            "        if len(a) <= 1:\n"
                            "            return a, 0\n"
                            "        mid = len(a) // 2\n"
                            "        left, lc = sort_count(a[:mid])\n"
                            "        right, rc = sort_count(a[mid:])\n"
                            "        merged, cnt = [], lc + rc\n"
                            "        i = j = 0\n"
                            "        while i < len(left) and j < len(right):\n"
                            "            if left[i] <= right[j]:\n"
                            "                merged.append(left[i]); i += 1\n"
                            "            else:\n"
                            "                merged.append(right[j]); cnt += len(left) - i; j += 1\n"
                            "        merged.extend(left[i:]); merged.extend(right[j:])\n"
                            "        return merged, cnt\n"
                            "    return sort_count(arr)[1]\n"
                            "```"
                        ),
                    }
                )
            # Candidate 2: subtle bug (counts equal elements as inversions & crashes on empty)
            return jdump(
                {
                    "instruction": "用 Python 实现函数 count_inversions(nums) 统计逆序对",
                    "input": "",
                    "output": (
                        "```python\n"
                        "def count_inversions(nums: list[int]) -> int:\n"
                        "    assert len(nums) > 0\n"
                        "    cnt = 0\n"
                        "    for i in range(len(nums)):\n"
                        "        for j in range(i + 1, len(nums)):\n"
                        "            if nums[i] >= nums[j]:\n"
                        "                cnt += 1\n"
                        "    return cnt\n"
                        "```"
                    ),
                }
            )

        if "对抗性与暴力对拍测试" in sys_prompt:
            return jdump(
                {
                    "cases": [
                        {"name": "basic", "tier": "functional", "code": "assert count_inversions([3, 1, 2]) == 2"},
                        {"name": "empty", "tier": "edge", "code": "assert count_inversions([]) == 0"},
                        {
                            "name": "oracle_random",
                            "tier": "oracle",
                            "code": (
                                "import random\n"
                                "rng = random.Random(42)\n"
                                "for _ in range(10):\n"
                                "    arr = [rng.randint(0, 4) for _ in range(10)]\n"
                                "    exp = sum(1 for i in range(len(arr)) for j in range(i+1, len(arr)) if arr[i] > arr[j])\n"
                                "    assert count_inversions(arr) == exp\n"
                            ),
                        },
                    ]
                }
            )

        if "成对评审专家" in sys_prompt:
            judge_calls += 1
            return jdump({"winner": "A", "score_a": 9.0, "score_b": 7.0, "confidence": 0.9, "reasoning": ""})

        if "数据质量评审专家" in sys_prompt:
            return jdump({"score": 9.5, "feedback": "归并实现正确高效", "issues": []})

        raise AssertionError(sys_prompt[:60])

    client = FakeDeepSeekClient(handler)
    wf = SynthesisWorkflow(
        client,
        best_of_n=2,
        quality_threshold=8.5,
        max_iterations=2,
        enable_evolution=False,
        enable_code_tests=True,
    )
    rec = await wf.arun("用 Python 实现函数 count_inversions(nums) 统计逆序对")

    assert rec.success is True
    assert judge_calls == 0  # Objective sandbox win bypassed LLM PairwiseJudge completely!
    assert "sort_count" in rec.example.output
    assert rec.iteration_history[0]["tests_passed_count"] == 3
    assert rec.iteration_history[0]["tests_total"] == 3
    assert len(rec.dpo_pairs) == 1
    assert rec.dpo_pairs[0].source == "execution_verified"
    assert "3/3" in rec.dpo_pairs[0].reason
    assert "1/3" in rec.dpo_pairs[0].reason


@pytest.mark.asyncio
async def test_execution_guided_best_of_n_tie_falls_back_to_pairwise_judge():
    """When both CODE candidates pass 100% of sandbox tests, PairwiseJudge breaks the tie."""
    gen_idx = 0
    judge_calls = 0

    def handler(messages, meta):
        nonlocal gen_idx, judge_calls
        sys_prompt = messages[0]["content"]
        user_prompt = messages[1]["content"]

        if "数据（SFT）合成专家" in sys_prompt:
            gen_idx += 1
            comment = "# O(1) clean" if gen_idx == 1 else "# verbose"
            return jdump(
                {
                    "instruction": "用 Python 实现函数 add(a, b)",
                    "input": "",
                    "output": f"```python\ndef add(a: int, b: int) -> int:\n    {comment}\n    return a + b\n```",
                }
            )
        if "对抗性与暴力对拍测试" in sys_prompt:
            return jdump(
                {
                    "cases": [
                        {"name": "basic", "tier": "functional", "code": "assert add(2, 3) == 5"},
                        {"name": "zero_neg", "tier": "edge", "code": "assert add(-1, 1) == 0"},
                    ]
                }
            )
        if "成对评审专家" in sys_prompt:
            judge_calls += 1
            a_part = user_prompt.split("=== 候选 B ===")[0]
            winner = "A" if "O(1) clean" in a_part else "B"
            return jdump(
                {
                    "winner": winner,
                    "score_a": 9.0 if winner == "A" else 7.5,
                    "score_b": 7.5 if winner == "A" else 9.0,
                    "confidence": 0.9,
                    "reasoning": "更简洁",
                }
            )
        if "数据质量评审专家" in sys_prompt:
            return jdump({"score": 9.2, "feedback": "通过", "issues": []})
        raise AssertionError(sys_prompt[:60])

    client = FakeDeepSeekClient(handler)
    wf = SynthesisWorkflow(
        client,
        best_of_n=2,
        quality_threshold=8.5,
        max_iterations=1,
        enable_evolution=False,
        enable_swap_check=True,
    )
    rec = await wf.arun("用 Python 实现函数 add(a, b)")

    assert rec.success is True
    assert judge_calls == 2  # A/B + swapped B/A tie-breaker ran!
    assert "O(1) clean" in rec.example.output
    assert len(rec.dpo_pairs) == 1
    assert rec.dpo_pairs[0].source == "best_of_n"


@pytest.mark.asyncio
async def test_interface_mismatch_never_emits_false_execution_verified_dpo():
    """Regression test: if a test accidentally calls optional len(obj) that Candidate 2 lacks,
    Candidate 2 MUST NOT be falsely marked as a rejected `execution_verified` DPO loser!
    """
    gen_idx = 0
    seen_test_prompts = []

    def handler(messages, meta):
        nonlocal gen_idx
        sys_prompt = messages[0]["content"]
        user_prompt = messages[1]["content"]

        if "数据（SFT）合成专家" in sys_prompt:
            gen_idx += 1
            if gen_idx == 1:
                return jdump(
                    {
                        "instruction": "用 Python 实现 Box 类",
                        "input": "",
                        "output": (
                            "```python\n"
                            "class Box:\n"
                            "    def __init__(self, v): self._v = v\n"
                            "    def get(self): return self._v\n"
                            "    def __len__(self): return 1\n"
                            "```"
                        ),
                    }
                )
            return jdump(
                {
                    "instruction": "用 Python 实现 Box 类",
                    "input": "",
                    "output": (
                        "```python\n"
                        "class Box:\n"
                        "    def __init__(self, v): self._v = v\n"
                        "    def get(self): return self._v\n"
                        "```"
                    ),
                }
            )
        if "黑盒规范" in sys_prompt:
            seen_test_prompts.append(user_prompt)
            # Even if LLM ignores black-box prompt and emits a len() test:
            return jdump(
                {
                    "cases": [
                        {"name": "core", "tier": "functional", "code": "assert Box(5).get() == 5"},
                        {"name": "accidental_len", "tier": "edge", "code": "assert len(Box(5)) == 1"},
                    ]
                }
            )
        if "成对评审专家" in sys_prompt:
            return jdump({"winner": "A", "score_a": 8.5, "score_b": 8.4, "confidence": 0.6, "reasoning": "接近"})
        if "数据质量评审专家" in sys_prompt:
            return jdump({"score": 9.0, "feedback": "正确", "issues": []})
        raise AssertionError(sys_prompt[:60])

    client = FakeDeepSeekClient(handler)
    wf = SynthesisWorkflow(
        client,
        best_of_n=2,
        quality_threshold=8.5,
        max_iterations=1,
        enable_evolution=False,
        enable_swap_check=False,
    )
    rec = await wf.arun("用 Python 实现 Box 类")

    # 1. Black-box prompt NEVER leaked Candidate 1's __len__ or self._v!
    assert seen_test_prompts and "__len__" not in seen_test_prompts[0]
    assert "_v" not in seen_test_prompts[0]
    # 2. Zero false `execution_verified` DPO pairs emitted!
    assert all(p.source != "execution_verified" for p in rec.dpo_pairs)


@pytest.mark.asyncio
async def test_codet_unanimous_fail_quarantines_faulty_llm_test_case():
    """If 0/2 valid independent candidates pass ONE hallucinated test case while passing
    all other cases, that faulty test case is quarantined instead of gaslighting Refiner.
    """
    gen_idx = 0

    def handler(messages, meta):
        nonlocal gen_idx
        sys_prompt = messages[0]["content"]
        if "数据（SFT）合成专家" in sys_prompt:
            gen_idx += 1
            body = "return a + b" if gen_idx == 1 else "return b + a"
            return jdump(
                {
                    "instruction": "用 Python 实现 add(a, b)",
                    "input": "",
                    "output": f"```python\ndef add(a, b):\n    {body}\n```",
                }
            )
        if "黑盒规范" in sys_prompt:
            return jdump(
                {
                    "cases": [
                        {"name": "valid_basic", "tier": "functional", "code": "assert add(2, 3) == 5"},
                        {"name": "valid_neg", "tier": "edge", "code": "assert add(-1, 1) == 0"},
                        # Intentionally hallucinated/buggy assertion: 2 + 2 == 5!
                        {"name": "faulty_hallucinated_test", "tier": "edge", "code": "assert add(2, 2) == 5"},
                    ]
                }
            )
        if "单元测试审计专家" in sys_prompt:
            return jdump({"verdict": "test_bug", "reason": "add(2, 2) 应为 4 而非 5，测试用例算错了期望"})
        if "成对评审专家" in sys_prompt:
            return jdump({"winner": "A", "score_a": 9.0, "score_b": 8.9, "confidence": 0.6, "reasoning": "一致"})
        if "数据质量评审专家" in sys_prompt:
            return jdump({"score": 9.4, "feedback": "实现正确", "issues": []})
        raise AssertionError(sys_prompt[:60])

    client = FakeDeepSeekClient(handler)
    wf = SynthesisWorkflow(
        client,
        best_of_n=2,
        quality_threshold=8.5,
        max_iterations=2,
        enable_evolution=False,
        enable_swap_check=False,
    )
    rec = await wf.arun("用 Python 实现 add(a, b)")

    assert rec.success is True
    assert rec.iterations == 1  # Not gaslit into pointless refiner loops!
    assert rec.iteration_history[0]["verification_passed"] is True
    assert rec.iteration_history[0]["tests_passed_count"] == 2
    assert rec.iteration_history[0]["tests_total"] == 2  # Faulty 0/2 test quarantined!
    assert rec.score == 9.4


@pytest.mark.asyncio
async def test_test_auditor_keeps_common_mode_bug_so_refiner_fixes_it():
    """When 0/2 candidates pass a VALID edge test, TestAuditor rules `common_bug`,
    keeps the test active, caps iter-1 score, and Refiner fixes the shared blind spot!
    """
    gen_idx = 0

    def handler(messages, meta):
        nonlocal gen_idx
        sys_prompt = messages[0]["content"]
        if "数据（SFT）合成专家" in sys_prompt:
            gen_idx += 1
            # Both candidates forget empty-list boundary (common-mode bug!)
            return jdump(
                {
                    "instruction": "用 Python 实现 safe_max(nums) 返回列表最大值，空列表返回 None",
                    "input": "",
                    "output": (
                        "```python\n"
                        "def safe_max(nums):\n"
                        f"    # variant {gen_idx}\n"
                        "    return max(nums)\n"
                        "```"
                    ),
                }
            )
        if "黑盒规范" in sys_prompt:
            return jdump(
                {
                    "cases": [
                        {"name": "normal", "tier": "functional", "code": "assert safe_max([1, 5, 2]) == 5"},
                        {"name": "empty_none", "tier": "edge", "code": "assert safe_max([]) is None"},
                    ]
                }
            )
        if "单元测试审计专家" in sys_prompt:
            return jdump({"verdict": "common_bug", "reason": "题目明确要求空列表返回 None，两个候选均遗漏了空列表判断"})
        if "成对评审专家" in sys_prompt:
            return jdump({"winner": "A", "score_a": 7.0, "score_b": 7.0, "confidence": 0.5, "reasoning": "同分"})
        if "数据质量评审专家" in sys_prompt:
            return jdump({"score": 9.5, "feedback": "评审完成", "issues": []})
        if "数据优化专家" in sys_prompt:
            return jdump(
                {
                    "instruction": "用 Python 实现 safe_max(nums) 返回列表最大值，空列表返回 None",
                    "input": "",
                    "output": (
                        "```python\n"
                        "def safe_max(nums):\n"
                        "    return max(nums) if nums else None\n"
                        "```"
                    ),
                }
            )
        raise AssertionError(sys_prompt[:60])

    client = FakeDeepSeekClient(handler)
    wf = SynthesisWorkflow(
        client,
        best_of_n=2,
        quality_threshold=8.5,
        max_iterations=3,
        enable_evolution=False,
        enable_swap_check=False,
    )
    rec = await wf.arun("用 Python 实现 safe_max(nums) 返回列表最大值，空列表返回 None")

    assert rec.success is True
    # Iteration 1 kept the common_bug test (1/2 passed -> capped <= 5.25!)
    assert rec.iteration_history[0]["verification_passed"] is False
    assert rec.iteration_history[0]["tests_passed_count"] == 1
    assert rec.iteration_history[0]["tests_total"] == 2
    assert rec.iteration_history[0]["score"] <= 5.5
    # Iteration 2 fixed by Refiner -> 2/2 passed!
    assert rec.iteration_history[1]["verification_passed"] is True
    assert rec.iteration_history[1]["tests_passed_count"] == 2
    assert rec.score == 9.5


@pytest.mark.asyncio
async def test_checklist_deterministic_scoring_prevents_score_inflation_and_injects_diverse_styles():
    """Verify:
    1. Best-of-N sends orthogonal strategy hints to candidates.
    2. Deterministic Checklist scoring overrides inflated LLM `score: 10.0` and triggers Refiner.
    """
    gen_sys_prompts: list[str] = []
    critic_round = 0

    def handler(messages, meta):
        nonlocal critic_round
        sys_prompt = messages[0]["content"]
        if "数据（SFT）合成专家" in sys_prompt:
            gen_sys_prompts.append(sys_prompt)
            return jdump(
                {
                    "instruction": "解释 RMSNorm 相比 LayerNorm 的改进",
                    "input": "",
                    "output": f"初稿版本 {len(gen_sys_prompts)}",
                }
            )
        if "成对评审专家" in sys_prompt:
            return jdump({"winner": "A", "score_a": 8.0, "score_b": 7.8, "confidence": 0.6, "reasoning": "A更清晰"})
        if "数据质量评审专家" in sys_prompt:
            critic_round += 1
            if critic_round == 1:
                # LLM tries to inflate subjective score to 10.0, but checklist has 1 critical fail + 1 partial!
                return jdump(
                    {
                        "checklist": [
                            {"criterion": "公式推导正确", "severity": "critical", "status": "fail", "note": "漏了均方根公式"},
                            {"criterion": "省去均值计算原因清晰", "severity": "critical", "status": "pass", "note": "清楚"},
                            {"criterion": "性能收益说明客观", "severity": "standard", "status": "partial", "note": "略泛泛"},
                            {"criterion": "结构简洁无注水", "severity": "standard", "status": "pass", "note": "好"},
                            {"criterion": "无虚构数据", "severity": "standard", "status": "pass", "note": "好"},
                        ],
                        "score": 10.0,
                        "feedback": "总体不错但缺公式",
                        "issues": [],
                    }
                )
            # Round 2 after Refiner fixes missing formula -> all pass -> 10.0
            return jdump(
                {
                    "checklist": [
                        {"criterion": "公式推导正确", "severity": "critical", "status": "pass", "note": "完整"},
                        {"criterion": "省去均值计算原因清晰", "severity": "critical", "status": "pass", "note": "清楚"},
                        {"criterion": "性能收益说明客观", "severity": "standard", "status": "pass", "note": "客观"},
                        {"criterion": "结构简洁无注水", "severity": "standard", "status": "pass", "note": "好"},
                        {"criterion": "无虚构数据", "severity": "standard", "status": "pass", "note": "好"},
                    ],
                    "score": 9.8,
                    "feedback": "全部达标",
                    "issues": [],
                }
            )
        if "数据优化专家" in sys_prompt:
            return jdump(
                {
                    "instruction": "解释 RMSNorm 相比 LayerNorm 的改进",
                    "input": "",
                    "output": "精修稿：补充 RMS(x)=sqrt(mean(x^2)+eps) 公式与显存/同步开销分析",
                }
            )
        raise AssertionError(sys_prompt[:60])

    client = FakeDeepSeekClient(handler)
    wf = SynthesisWorkflow(
        client,
        best_of_n=3,
        quality_threshold=8.5,
        max_iterations=3,
        enable_evolution=False,
        enable_swap_check=False,
    )
    rec = await wf.arun("解释 RMSNorm 相比 LayerNorm 的改进")

    # 1. All 3 Best-of-N candidates received distinct orthogonal strategy hints
    assert len(gen_sys_prompts) == 3
    assert len(set(gen_sys_prompts)) == 3
    assert all("策略侧重：" in p for p in gen_sys_prompts)

    # 2. Round 1 deterministic score overrode LLM's inflated 10.0 -> (0+2+0.5+1+1)/7 * 10 = 6.43 <= 7.2
    assert rec.iteration_history[0]["score"] == pytest.approx(6.43, abs=0.05)
    assert rec.iteration_history[0]["checklist_passed"] == 3
    assert rec.iteration_history[0]["checklist_total"] == 5
    # 3. Refiner triggered and fixed it on Round 2 -> 10.0 + harvested refinement DPO pair!
    assert rec.iterations == 2
    assert rec.score == 10.0
    assert any(p.source == "refinement" for p in rec.dpo_pairs)


@pytest.mark.asyncio
async def test_frozen_checklist_and_rollback_critique_stay_synchronized():
    """Rigor regression test covering two subtle state-machine invariants:
    1. Iteration 2+ Critic MUST receive Iteration 1's frozen checklist criteria (no moving goalpost).
    2. When Iteration 2 degrades and rolls back to Iteration 1's best_draft, Iteration 3's Refiner
       MUST receive Iteration 1's matching best_critique (not Iteration 2's discarded critique).
    """
    critic_prompts: list[str] = []
    refiner_prompts: list[str] = []
    critic_round = 0

    def handler(messages, meta):
        nonlocal critic_round
        sys_prompt = messages[0]["content"]
        user_prompt = messages[1]["content"]

        if "数据（SFT）合成专家" in sys_prompt:
            return jdump({"instruction": "解释 FlashAttention 的分块原理", "input": "", "output": "初稿V1-含IO分析"})

        if "数据质量评审专家" in sys_prompt:
            critic_round += 1
            critic_prompts.append(sys_prompt)
            if critic_round == 1:
                return jdump(
                    {
                        "checklist": [
                            {"criterion": "明确区分 HBM 与 SRAM 带宽瓶颈", "severity": "critical", "status": "pass", "note": "好"},
                            {"criterion": "给出 online softmax 递推公式", "severity": "critical", "status": "partial", "note": "缺缩放因子"},
                            {"criterion": "说明重计算权衡", "severity": "standard", "status": "pass", "note": "好"},
                        ],
                        "score": 8.0,
                        "feedback": "V1反馈：仅缺 online softmax 缩放因子",
                        "issues": ["V1_ISSUE_ONLINE_SOFTMAX"],
                    }
                )
            if critic_round == 2:
                # Degraded draft -> triggers rollback!
                return jdump(
                    {
                        "checklist": [
                            {"criterion": "明确区分 HBM 与 SRAM 带宽瓶颈", "severity": "critical", "status": "fail", "note": "删丢了"},
                            {"criterion": "给出 online softmax 递推公式", "severity": "critical", "status": "fail", "note": "写错"},
                            {"criterion": "说明重计算权衡", "severity": "standard", "status": "pass", "note": "好"},
                        ],
                        "score": 2.0,
                        "feedback": "V2反馈：严重退化",
                        "issues": ["V2_DISCARDED_ISSUE"],
                    }
                )
            return jdump(
                {
                    "checklist": [
                        {"criterion": "明确区分 HBM 与 SRAM 带宽瓶颈", "severity": "critical", "status": "pass", "note": "好"},
                        {"criterion": "给出 online softmax 递推公式", "severity": "critical", "status": "pass", "note": "补齐"},
                        {"criterion": "说明重计算权衡", "severity": "standard", "status": "pass", "note": "好"},
                    ],
                    "score": 10.0,
                    "feedback": "V3全部达标",
                    "issues": [],
                }
            )

        if "数据优化专家" in sys_prompt:
            refiner_prompts.append(user_prompt)
            if len(refiner_prompts) == 1:
                return jdump({"instruction": "解释 FlashAttention 的分块原理", "input": "", "output": "退化稿V2"})
            return jdump({"instruction": "解释 FlashAttention 的分块原理", "input": "", "output": "完善稿V3"})

        raise AssertionError(sys_prompt[:60])

    client = FakeDeepSeekClient(handler)
    wf = SynthesisWorkflow(
        client,
        best_of_n=1,
        quality_threshold=9.0,
        max_iterations=3,
        enable_evolution=False,
    )
    rec = await wf.arun("解释 FlashAttention 的分块原理")

    assert rec.success is True
    assert rec.score == 10.0
    # 1. Iteration 2 & 3 Critics received Iteration 1's frozen checklist criteria!
    assert "固定 Checklist 复评" not in critic_prompts[0]
    assert "固定 Checklist 复评" in critic_prompts[1]
    assert "给出 online softmax 递推公式" in critic_prompts[1]
    assert "固定 Checklist 复评" in critic_prompts[2]
    # 2. After Round 2 rolled back to V1, Round 3's Refiner saw V1's draft AND V1's matching critique!
    assert len(refiner_prompts) == 2
    assert "初稿V1-含IO分析" in refiner_prompts[1]
    assert "V1_ISSUE_ONLINE_SOFTMAX" in refiner_prompts[1]
    assert "V2_DISCARDED_ISSUE" not in refiner_prompts[1]
