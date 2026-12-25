"""Reproducible large-scale 3-way ablation on official HumanEval & Sanitized-MBPP benchmarks.

Draws a deterministic, zero-selection-bias stratified sample (`seed=42`) of 60 tasks:
  - 30 tasks from OpenAI HumanEval (164 total)
  - 30 tasks from Google Research Sanitized-MBPP (427 total)
(Excluding only the ~1% of problems whose official canonical solution requires sandbox-blocked
syscalls like `eval()` or `sys`.)

Compares 3 controlled arms (`quality_threshold=9.0`, `max_iterations=2`):
  - A0_Baseline  : N=1, holistic 0-10 Critic, no sandbox execution
  - A1_Checklist : N=1, frozen 5-item Checklist Critic, no sandbox execution
  - A2_Full_v31  : N=3, Execution-Guided Best-of-N + Black-Box Sandbox + 0/K TestAuditor + Frozen Checklist

Every synthesized output AND every `execution_verified` DPO pair is independently verified
against the benchmark's official ground-truth unit tests (never exposed to the pipeline).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import random
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

from config.settings import settings
from src.core.code_sandbox import (
    CodeSandbox,
    CodeTestCase,
    extract_interface_stub,
    extract_python_code,
)
from src.graph.workflow import SynthesisWorkflow
from src.llm.deepseek_client import DeepSeekClient

DEFAULT_BENCH_DIR = Path(os.environ.get("MLC_BENCHMARK_DIR", "data/benchmarks"))
OUT_DIR = Path("data/output/ablation_hf60")
SUMMARY_PATH = OUT_DIR / "ablation_summary.json"
SAMPLE_CACHE = OUT_DIR / "sampled_60_tasks.json"

N_HUMANEVAL = 30
N_MBPP = 30
SEED = 42
CONCURRENCY = 8

ARMS = [
    {
        "name": "A0_Baseline",
        "label": "A0: Baseline (N=1, Holistic, No Sandbox)",
        "kwargs": dict(
            best_of_n=1,
            use_checklist=False,
            enable_code_tests=False,
            max_iterations=2,
            quality_threshold=9.0,
        ),
    },
    {
        "name": "A1_Checklist",
        "label": "A1: +Frozen Checklist (N=1, No Sandbox)",
        "kwargs": dict(
            best_of_n=1,
            use_checklist=True,
            enable_code_tests=False,
            max_iterations=2,
            quality_threshold=9.0,
        ),
    },
    {
        "name": "A2_Full_v31",
        "label": "A2: Full v3.1 (N=3, Exec-Guided + Checklist)",
        "kwargs": dict(
            best_of_n=3,
            use_checklist=True,
            enable_code_tests=True,
            max_iterations=2,
            quality_threshold=9.0,
        ),
    },
]


def prepare_sampled_tasks(bench_dir: Path) -> List[Dict[str, Any]]:
    """Build deterministic 60-task stratified sample (30 HumanEval + 30 Sanitized-MBPP)."""
    if SAMPLE_CACHE.exists():
        return json.loads(SAMPLE_CACHE.read_text(encoding="utf-8"))

    he_path = bench_dir / "HumanEval.jsonl"
    mbpp_path = bench_dir / "sanitized-mbpp.json"
    if not he_path.exists() or not mbpp_path.exists():
        raise FileNotFoundError(
            f"未在 {bench_dir} 找到 HumanEval.jsonl 或 sanitized-mbpp.json。"
            "请从 openai/human-eval 与 google-research/mbpp 下载并放入该目录，或通过 --bench-dir 指定路径。"
        )

    sb = CodeSandbox(timeout=5.0, memory_mb=512)
    rng = random.Random(SEED)

    # 1. HumanEval pool (exclude only canonical solutions requiring blocked eval/sys)
    he_raw = [
        json.loads(ln)
        for ln in he_path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    rng.shuffle(he_raw)
    he_selected: List[Dict[str, Any]] = []
    for row in he_raw:
        if len(he_selected) >= N_HUMANEVAL:
            break
        canon = row["prompt"] + row["canonical_solution"]
        test_code = f"{row['test']}\ncheck({row['entry_point']})\n"
        if not sb.validate(canon, [CodeTestCase(name="gt", tier="oracle", code=test_code)]).passed:
            continue
        prompt = (
            "用 Python 完整实现以下函数（保留函数名、参数签名与必要 import，放到 ```python 代码块中）：\n\n"
            f"```python\n{row['prompt'].strip()}\n```"
        )
        he_selected.append(
            {
                "id": row["task_id"].replace("/", "_"),
                "benchmark": "HumanEval",
                "entry_point": row["entry_point"],
                "prompt": prompt,
                "gt_test_code": test_code,
            }
        )

    # 2. Sanitized-MBPP pool (include public interface stub per standard MBPP eval protocol)
    mbpp_raw = json.loads(mbpp_path.read_text(encoding="utf-8"))
    rng.shuffle(mbpp_raw)
    mbpp_selected: List[Dict[str, Any]] = []
    for row in mbpp_raw:
        if len(mbpp_selected) >= N_MBPP:
            break
        imports = "\n".join(row.get("test_imports") or [])
        tests = "\n".join(row.get("test_list") or [])
        test_code = f"{imports}\n{tests}\n".strip()
        if not sb.validate(row["code"], [CodeTestCase(name="gt", tier="oracle", code=test_code)]).passed:
            continue
        stub = extract_interface_stub(row["code"])
        if not stub:
            continue
        prompt = (
            f"用 Python 实现以下需求，并严格匹配给定的函数签名（放到 ```python 代码块中）：\n\n"
            f"需求：{row['prompt'].strip()}\n\n"
            f"目标函数签名：\n```python\n{stub}\n```"
        )
        mbpp_selected.append(
            {
                "id": f"MBPP_{row['task_id']}",
                "benchmark": "Sanitized-MBPP",
                "entry_point": stub.splitlines()[0],
                "prompt": prompt,
                "gt_test_code": test_code,
            }
        )

    tasks = he_selected + mbpp_selected
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SAMPLE_CACHE.write_text(json.dumps(tasks, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Prepared {len(tasks)} tasks ({len(he_selected)} HumanEval + {len(mbpp_selected)} Sanitized-MBPP)")
    return tasks


def verify_ground_truth(output_text: str, gt_test_code: str) -> tuple[bool, str]:
    code = extract_python_code(output_text)
    if not code:
        return False, "no_code_block"
    sb = CodeSandbox(timeout=5.0, memory_mb=512)
    res = sb.validate(code, [CodeTestCase(name="official_gt", tier="oracle", code=gt_test_code)])
    return res.passed, (res.error or "PASS")[:200]


async def run_arm(arm: Dict[str, Any], tasks: List[Dict[str, Any]]) -> Dict[str, Any]:
    ckpt_path = OUT_DIR / f"{arm['name']}.jsonl"
    completed: Dict[str, Dict[str, Any]] = {}
    if ckpt_path.exists():
        for ln in ckpt_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    row = json.loads(ln)
                    if row.get("success"):
                        completed[row["task_id"]] = row
                except Exception:
                    pass

    pending = [t for t in tasks if t["id"] not in completed]
    client = DeepSeekClient(app_settings=settings)
    sem = asyncio.Semaphore(CONCURRENCY)
    lock = asyncio.Lock()
    t0 = time.perf_counter()
    done_cnt = len(completed)

    try:
        async def _eval_one(task_cfg: Dict[str, Any]) -> None:
            nonlocal done_cnt
            async with sem:
                wf = SynthesisWorkflow(client, app_settings=settings, **arm["kwargs"])
                rec = await wf.arun(task_cfg["prompt"], task_id=f"{arm['name']}_{task_cfg['id']}")

            gt_passed, gt_msg = (False, "synthesis_failed")
            if rec.example is not None:
                gt_passed, gt_msg = verify_ground_truth(rec.example.output, task_cfg["gt_test_code"])

            exec_dpo_checks = []
            for p in rec.dpo_pairs:
                if p.source == "execution_verified":
                    c_ok, _ = verify_ground_truth(p.chosen, task_cfg["gt_test_code"])
                    r_ok, _ = verify_ground_truth(p.rejected, task_cfg["gt_test_code"])
                    exec_dpo_checks.append(
                        {"chosen_gt": c_ok, "rejected_gt": r_ok, "strictly_valid": c_ok and not r_ok}
                    )

            iter1_score = rec.iteration_history[0]["score"] if rec.iteration_history else 0.0
            row = {
                "task_id": task_cfg["id"],
                "benchmark": task_cfg["benchmark"],
                "success": rec.success,
                "iter1_score": iter1_score,
                "final_score": rec.score,
                "iterations": rec.iterations,
                "refiner_triggered": rec.iterations > 1,
                "rolled_back": any(h.get("rolled_back") for h in rec.iteration_history),
                "gt_passed": gt_passed,
                "gt_msg": gt_msg,
                "dpo_total": len(rec.dpo_pairs),
                "dpo_exec_verified": sum(1 for p in rec.dpo_pairs if p.source == "execution_verified"),
                "dpo_best_of_n": sum(1 for p in rec.dpo_pairs if p.source == "best_of_n"),
                "dpo_refinement": sum(1 for p in rec.dpo_pairs if p.source == "refinement"),
                "exec_dpo_checks": exec_dpo_checks,
                "usage": rec.usage.model_dump(),
                "error": rec.error,
            }
            async with lock:
                with ckpt_path.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
                completed[task_cfg["id"]] = row
                done_cnt += 1
                if done_cnt % 10 == 0 or done_cnt == len(tasks):
                    ok_so_far = sum(1 for r in completed.values() if r["gt_passed"])
                    print(
                        f"  [{arm['name']}] {done_cnt}/{len(tasks)} done | "
                        f"GT pass so far: {ok_so_far}/{done_cnt} ({100*ok_so_far/done_cnt:.1f}%)"
                    )

        if pending:
            await asyncio.gather(*(_eval_one(t) for t in pending))
    finally:
        await client.aclose()

    elapsed = round(time.perf_counter() - t0, 1)
    ordered = [completed[t["id"]] for t in tasks if t["id"] in completed]
    he_rows = [r for r in ordered if r["benchmark"] == "HumanEval"]
    mb_rows = [r for r in ordered if r["benchmark"] == "Sanitized-MBPP"]

    iter1_scores = [r["iter1_score"] for r in ordered if r["success"]]
    final_scores = [r["final_score"] for r in ordered if r["success"]]
    total_cost = round(sum(r["usage"]["estimated_cost_cny"] for r in ordered), 4)
    total_prompt = sum(r["usage"]["prompt_tokens"] for r in ordered)
    total_hit = sum(r["usage"]["prompt_cache_hit_tokens"] for r in ordered)
    total_tokens = sum(r["usage"]["prompt_tokens"] + r["usage"]["completion_tokens"] for r in ordered)

    # False-accept rate: broken code (gt_passed=False) that Critic still scored >= 8.5 (rubber-stamped!)
    broken_rows = [r for r in ordered if r["success"] and not r["gt_passed"]]
    false_accepts = [r for r in broken_rows if r["final_score"] >= 8.5]

    all_exec_checks = [chk for r in ordered for chk in r["exec_dpo_checks"]]
    exec_valid_cnt = sum(1 for chk in all_exec_checks if chk["strictly_valid"])

    return {
        "arm": arm["name"],
        "label": arm["label"],
        "n_tasks": len(ordered),
        "elapsed_sec": elapsed,
        "gt_passed": sum(1 for r in ordered if r["gt_passed"]),
        "gt_pass_rate": round(sum(1 for r in ordered if r["gt_passed"]) / len(ordered), 4) if ordered else 0.0,
        "humaneval_passed": sum(1 for r in he_rows if r["gt_passed"]),
        "humaneval_total": len(he_rows),
        "mbpp_passed": sum(1 for r in mb_rows if r["gt_passed"]),
        "mbpp_total": len(mb_rows),
        "broken_total": len(broken_rows),
        "false_accept_ge_8_5": len(false_accepts),
        "iter1_mean": round(statistics.mean(iter1_scores), 2) if iter1_scores else 0.0,
        "iter1_std": round(statistics.pstdev(iter1_scores), 2) if len(iter1_scores) > 1 else 0.0,
        "final_mean": round(statistics.mean(final_scores), 2) if final_scores else 0.0,
        "refiner_triggered": sum(1 for r in ordered if r["refiner_triggered"]),
        "rollbacks": sum(1 for r in ordered if r["rolled_back"]),
        "dpo_total": sum(r["dpo_total"] for r in ordered),
        "dpo_exec_verified": sum(r["dpo_exec_verified"] for r in ordered),
        "dpo_exec_gt_valid": exec_valid_cnt,
        "dpo_best_of_n": sum(r["dpo_best_of_n"] for r in ordered),
        "dpo_refinement": sum(r["dpo_refinement"] for r in ordered),
        "cost_cny": total_cost,
        "total_tokens": total_tokens,
        "cache_hit_rate": round(total_hit / total_prompt, 3) if total_prompt > 0 else 0.0,
    }


async def main() -> None:
    parser = argparse.ArgumentParser(description="Run 3-way N=60 HumanEval + Sanitized-MBPP ablation")
    parser.add_argument("--bench-dir", type=Path, default=DEFAULT_BENCH_DIR, help="Directory with HumanEval.jsonl and sanitized-mbpp.json")
    args = parser.parse_args()

    tasks = prepare_sampled_tasks(args.bench_dir)
    summaries = []
    for arm in ARMS:
        print(f"\n=== Running {arm['label']} (N={len(tasks)}) ===")
        s = await run_arm(arm, tasks)
        summaries.append(s)
        print(
            f"  RESULT: GT={s['gt_passed']}/{s['n_tasks']} ({100*s['gt_pass_rate']:.1f}%) "
            f"[HE {s['humaneval_passed']}/{s['humaneval_total']}, MBPP {s['mbpp_passed']}/{s['mbpp_total']}] | "
            f"FalseAccept(>=8.5)={s['false_accept_ge_8_5']}/{s['broken_total']} | "
            f"Refiner={s['refiner_triggered']}/{s['n_tasks']} | "
            f"DPO={s['dpo_total']} (exec={s['dpo_exec_verified']}, gt_valid={s['dpo_exec_gt_valid']}) | "
            f"Cost=¥{s['cost_cny']:.4f}"
        )

    SUMMARY_PATH.write_text(json.dumps(summaries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved N={len(tasks)} ablation summary to {SUMMARY_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
