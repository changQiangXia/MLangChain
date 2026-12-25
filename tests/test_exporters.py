"""Tests for multi-format SFT & DPO exporters."""

import json
from pathlib import Path

from src.core.exporters import export_bundle
from src.schemas import DPOPair, SFTExample, SynthesisRecord, TaskType


def test_export_bundle_writes_messages_sharegpt_alpaca_dpo_and_think(tmp_path: Path):
    ex = SFTExample(
        instruction="推导缩放点积注意力的方差",
        output="因为每个分量独立同分布且方差为 1，点积方差为 d_k，除以 sqrt(d_k) 后方差恢复为 1。",
        reasoning_trace="先设 q, k 各分量均值为 0、方差为 1，计算 sum(q_i * k_i) 的方差...",
    )
    pair = DPOPair(
        prompt=ex.full_prompt,
        chosen=ex.formatted_output(include_think=True),
        rejected="因为需要防止数值太大。",
        source="refinement",
        score_margin=2.1,
        task_type="reasoning",
    )
    rec = SynthesisRecord(
        task_id="abc123",
        original_task="为什么除以 sqrt(d_k)",
        evolved_task=ex.instruction,
        task_type=TaskType.REASONING,
        success=True,
        score=9.2,
        iterations=2,
        stopped_reason="quality_threshold_reached",
        example=ex,
        dpo_pairs=[pair, pair],  # intentional duplicate pair to verify dedup
    )

    written = export_bundle(
        [rec],
        tmp_path,
        formats=("messages", "sharegpt", "alpaca"),
        include_think=True,
    )

    msg_row = json.loads(written["sft_messages"].read_text(encoding="utf-8").strip())
    assert msg_row["messages"][0]["role"] == "user"
    assert msg_row["messages"][1]["role"] == "assistant"
    assert "<think>" in msg_row["messages"][1]["content"]

    sg_row = json.loads(written["sft_sharegpt"].read_text(encoding="utf-8").strip())
    assert sg_row["conversations"][0]["from"] == "human"
    assert sg_row["conversations"][1]["from"] == "gpt"

    alp_row = json.loads(written["sft_alpaca"].read_text(encoding="utf-8").strip())
    assert alp_row["instruction"] == ex.instruction
    assert "<think>" in alp_row["output"]

    dpo_lines = [ln for ln in written["dpo"].read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(dpo_lines) == 1  # deduplicated
    dpo_row = json.loads(dpo_lines[0])
    assert dpo_row["metadata"]["source"] == "refinement"
    assert dpo_row["metadata"]["score_margin"] == 2.1
