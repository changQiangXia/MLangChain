"""Tests for async BatchRunner: concurrency, checkpoint/resume, dedup, and exports."""

import json
from pathlib import Path

import pytest

from src.pipeline.batch_runner import BatchRunner
from tests.conftest import FakeDeepSeekClient, jdump


def _make_batch_client(call_counter: dict) -> FakeDeepSeekClient:
    def handler(messages, meta):
        sys_prompt = messages[0]["content"]
        user_prompt = messages[1]["content"]

        if "数据（SFT）合成专家" in sys_prompt:
            call_counter["gen"] += 1
            if "低分题" in user_prompt:
                return jdump({"instruction": "低分题", "input": "", "output": "太差了"})
            if "重复题B" in user_prompt:
                # Near-identical output to 重复题A to verify MinHash dedup
                return jdump(
                    {
                        "instruction": "解释注意力机制的核心计算流程",
                        "input": "",
                        "output": "缩放点积注意力将 Query、Key、Value 进行线性投影后计算 softmax(QK^T / sqrt(d_k))V，输出上下文表示。",
                    }
                )
            if "重复题A" in user_prompt:
                return jdump(
                    {
                        "instruction": "解释注意力机制的核心计算流程",
                        "input": "",
                        "output": "缩放点积注意力将 Query、Key、Value 做线性投影后计算 softmax(QK^T / sqrt(d_k))V，得到上下文表示。",
                    }
                )
            return jdump(
                {
                    "instruction": user_prompt.replace("目标指令：", "").strip(),
                    "input": "",
                    "output": f"针对【{user_prompt[:30]}】的高质量专业解答。",
                }
            )

        if "数据质量评审专家" in sys_prompt:
            if "太差了" in user_prompt:
                return jdump({"score": 5.5, "feedback": "过于简略", "issues": ["缺少内容"]})
            return jdump({"score": 9.0, "feedback": "准确清晰", "issues": []})

        if "数据优化专家" in sys_prompt:
            return jdump({"instruction": "低分题", "input": "", "output": "太差了"})

        raise AssertionError(sys_prompt[:60])

    return FakeDeepSeekClient(handler)


@pytest.mark.asyncio
async def test_batch_runner_filters_dedups_and_resumes_from_checkpoint(tmp_path: Path):
    tasks = [
        "解释 Transformer 位置编码的作用",
        "重复题A：解释注意力机制",
        "重复题B：解释注意力机制",
        "低分题：随便说点什么",
    ]

    # Run 1: fresh batch execution
    counter1 = {"gen": 0}
    runner1 = BatchRunner(
        _make_batch_client(counter1),
        max_concurrency=3,
        min_quality_score=7.5,
        dedup_threshold=0.75,
        best_of_n=1,
        max_iterations=1,
        enable_evolution=False,
    )
    accepted1, summary1 = await runner1.run(tasks, tmp_path, formats=("messages", "alpaca"))

    assert summary1.total_tasks == 4
    assert summary1.resumed_from_checkpoint == 0
    assert summary1.accepted_sft == 2  # Task 1 + 重复题A
    assert summary1.filtered_duplicate == 1  # 重复题B caught by MinHash
    assert summary1.filtered_low_score == 1  # 低分题 filtered
    assert counter1["gen"] == 4
    assert (tmp_path / "sft_messages.jsonl").exists()
    assert (tmp_path / "sft_alpaca.jsonl").exists()
    assert (tmp_path / "dpo_pairs.jsonl").exists()
    assert (tmp_path / "summary.json").exists()

    # Exact per-task usage tracking (no cross-task leakage under concurrency)
    for rec in accepted1:
        assert rec.usage.calls == 2  # 1 gen + 1 critic

    # Run 2: resume with same tasks + 1 new task -> skips all 4 completed tasks!
    counter2 = {"gen": 0}
    runner2 = BatchRunner(
        _make_batch_client(counter2),
        max_concurrency=3,
        min_quality_score=7.5,
        dedup_threshold=0.75,
        best_of_n=1,
        max_iterations=1,
        enable_evolution=False,
    )
    tasks_v2 = tasks + ["解释 AdamW 相比 Adam 的权重衰减改进"]
    accepted2, summary2 = await runner2.run(tasks_v2, tmp_path, formats=("messages",), resume=True)

    assert summary2.resumed_from_checkpoint == 4
    assert counter2["gen"] == 1  # Only the 1 brand-new task invoked the LLM!
    assert summary2.accepted_sft == 3
    lines = [
        json.loads(ln)
        for ln in (tmp_path / "sft_messages.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert len(lines) == 3
