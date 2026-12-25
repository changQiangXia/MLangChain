"""Multi-format SFT & DPO dataset exporters (OpenAI messages, ShareGPT, Alpaca, DPO)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, List, Literal, Sequence

from src.schemas import DPOPair, SFTExample, SynthesisRecord

SFTFormat = Literal["messages", "sharegpt", "alpaca"]


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with target.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def export_sft(
    examples: Sequence[SFTExample],
    output_path: str | Path,
    *,
    fmt: SFTFormat = "messages",
    include_think: bool = True,
) -> int:
    """Export SFT examples to OpenAI `messages`, `sharegpt`, or `alpaca` JSONL."""
    if fmt == "messages":
        rows = (ex.to_messages(include_think=include_think) for ex in examples)
    elif fmt == "sharegpt":
        rows = (ex.to_sharegpt(include_think=include_think) for ex in examples)
    elif fmt == "alpaca":
        rows = (ex.to_alpaca(include_think=include_think) for ex in examples)
    else:
        raise ValueError(f"不支持的 SFT 导出格式: {fmt}")
    return write_jsonl(output_path, rows)


def export_dpo(pairs: Sequence[DPOPair], output_path: str | Path) -> int:
    """Export harvested preference pairs to DPO/ORPO JSONL."""
    return write_jsonl(output_path, (p.to_dpo_dict() for p in pairs))


def export_bundle(
    records: Sequence[SynthesisRecord],
    output_dir: str | Path,
    *,
    formats: Sequence[SFTFormat] = ("messages", "alpaca"),
    include_think: bool = True,
) -> dict[str, Path]:
    """Export SFT dataset(s), DPO preference pairs, and full audit trail into `output_dir`."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    examples: List[SFTExample] = [r.example for r in records if r.success and r.example is not None]
    dpo_pairs: List[DPOPair] = []
    seen_pairs: set[tuple[str, str, str]] = set()
    for r in records:
        for p in r.dpo_pairs:
            key = (p.prompt, p.chosen, p.rejected)
            if key not in seen_pairs:
                seen_pairs.add(key)
                dpo_pairs.append(p)

    written: dict[str, Path] = {}
    for fmt in formats:
        fp = out / f"sft_{fmt}.jsonl"
        export_sft(examples, fp, fmt=fmt, include_think=include_think)
        written[f"sft_{fmt}"] = fp

    dpo_path = out / "dpo_pairs.jsonl"
    export_dpo(dpo_pairs, dpo_path)
    written["dpo"] = dpo_path

    audit_path = out / "audit_records.jsonl"
    write_jsonl(audit_path, (r.model_dump(mode="json") for r in records))
    written["audit"] = audit_path

    return written
