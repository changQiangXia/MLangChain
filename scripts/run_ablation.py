"""Reproducible 3-way ablation benchmark with independent ground-truth CODE oracles.

Compares on 6 challenging tasks (4 tricky CODE + 2 deep REASONING/GENERAL):
  - A0 (Baseline)          : N=1, holistic 0-10 Critic, no sandbox execution
  - A1 (+Frozen Checklist) : N=1, frozen 5-item Checklist Critic, no sandbox execution
  - A2 (Full v3.1)         : N=3, Execution-Guided Best-of-N + Black-Box Sandbox + 0/K TestAuditor + Frozen Checklist

All CODE outputs are evaluated by completely independent hand-written brute-force oracles
never exposed to the synthesis pipeline.
"""

from __future__ import annotations

import asyncio
import json
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List

from config.settings import settings
from src.core.code_sandbox import CodeSandbox, CodeTestCase, extract_python_code
from src.graph.workflow import SynthesisWorkflow
from src.llm.deepseek_client import DeepSeekClient

OUT_PATH = Path("data/output/ablation_results.json")

TASKS: List[Dict[str, Any]] = [
    {
        "id": "lfu_cache",
        "kind": "code",
        "prompt": (
            "用 Python 实现支持 O(1) get(key) 和 put(key, value) 的 LFU 缓存类 LFUCache(capacity)，"
            "未命中返回 -1，频率相同时淘汰最久未使用的键，要求正确处理 capacity=0 和重复更新已存在键的边界。"
        ),
        "oracle_code": """
import random
class _OraLFU:
    def __init__(self, cap):
        self.cap = max(0, cap); self.t = 0; self.d = {}
    def get(self, k):
        if k not in self.d: return -1
        self.t += 1; self.d[k][1] += 1; self.d[k][2] = self.t; return self.d[k][0]
    def put(self, k, v):
        if self.cap <= 0: return
        self.t += 1
        if k in self.d:
            self.d[k][0] = v; self.d[k][1] += 1; self.d[k][2] = self.t; return
        if len(self.d) >= self.cap:
            vic = min(self.d.items(), key=lambda kv: (kv[1][1], kv[1][2]))[0]
            del self.d[vic]
        self.d[k] = [v, 1, self.t]

rng = random.Random(2026)
for cap in (0, 1, 2, 3):
    c, o = LFUCache(cap), _OraLFU(cap)
    for _ in range(150):
        k = rng.randint(0, 6)
        if rng.random() < 0.5:
            assert c.get(k) == o.get(k)
        else:
            v = rng.randint(-5, 50)
            c.put(k, v); o.put(k, v)
""",
    },
    {
        "id": "eval_expr",
        "kind": "code",
        "prompt": (
            "用 Python 实现函数 evaluate_expr(s: str) -> int，解析并计算包含整数、+、-、*、/、嵌套括号 () 和空格的算术表达式，"
            "要求支持一元负号（如 '-3 + 2 * (-4 + 1)' 和 '-(2 + 3)'），且整数除法向零截断（例如 -7 / 2 == -3）。"
        ),
        "oracle_code": """
cases = [
    ("3+2*2", 7),
    (" 3/2 ", 1),
    (" 3+5 / 2 ", 5),
    ("-7 / 2", -3),
    ("7 / -2", -3),
    ("-7 / -2", 3),
    ("-3 + 2 * (-4 + 1)", -9),
    ("-(2 + 3) * (-4)", 20),
    ("10 - (3 - (2 - 5))", 4),
    ("((2 + 3) * (4 - 7)) / 2", -7),
    ("-(-(-5))", -5),
    ("0 - (-10 / 3)", 3),
    ("14 - 3 / 2", 13),
    ("2 * (5 + 5 * 2) / 3 + (6 / 2 + 8)", 21),
]
for expr, expected in cases:
    got = evaluate_expr(expr)
    assert got == expected, f"expr={expr!r}: got={got}, expected={expected}"
""",
    },
    {
        "id": "insert_merge_interval",
        "kind": "code",
        "prompt": (
            "用 Python 实现函数 insert_and_merge(intervals: list[list[int]], new_interval: list[int]) -> list[list[int]]，"
            "向已按起点升序且互不重叠的区间列表插入新区间并合并所有重叠或端点相接区间（如 [1,2] 与 [2,3] 合并为 [1,3]），"
            "要求不得原地修改输入的 intervals 或 new_interval，并正确处理空列表与负数区间。"
        ),
        "oracle_code": """
import random
def _ora(intervals, new_iv):
    arr = sorted([list(iv) for iv in intervals] + [list(new_iv)])
    out = []
    for s, e in arr:
        if not out or s > out[-1][1]:
            out.append([s, e])
        else:
            out[-1][1] = max(out[-1][1], e)
    return out

# Empty + touching + negative
assert insert_and_merge([], [1, 5]) == [[1, 5]]
assert insert_and_merge([[-10, -5], [-2, 0]], [-5, -2]) == [[-10, 0]]

rng = random.Random(2026)
for _ in range(60):
    pts = sorted(rng.sample(range(-30, 31), rng.choice([0, 2, 4, 6, 8])))
    ivs = [[pts[i], pts[i + 1]] for i in range(0, len(pts), 2)]
    a, b = sorted([rng.randint(-35, 35), rng.randint(-35, 35)])
    snap_ivs = [list(x) for x in ivs]
    snap_new = [a, b]
    got = insert_and_merge(ivs, [a, b])
    assert ivs == snap_ivs, "Input intervals was mutated!"
    assert got == _ora(snap_ivs, snap_new), f"ivs={snap_ivs}, new={snap_new}, got={got}"
""",
    },
    {
        "id": "min_window_sub",
        "kind": "code",
        "prompt": (
            "用 Python 实现函数 min_window(s: str, t: str) -> str，返回字符串 s 中涵盖 t 所有字符（含重复字符频次）的最小长度子串；"
            "若不存在则返回空字符串 ''；若 t 为空字符串则返回 ''。"
        ),
        "oracle_code": """
import random
from collections import Counter
def _ora_len(s, t):
    if not t or len(t) > len(s):
        return 0
    need = Counter(t)
    best = None
    for i in range(len(s)):
        c = Counter()
        for j in range(i, len(s)):
            c[s[j]] += 1
            if all(c[k] >= v for k, v in need.items()):
                cand = s[i:j+1]
                if best is None or len(cand) < len(best):
                    best = cand
                break
    return len(best) if best is not None else 0

assert min_window("ADOBECODEBANC", "ABC") == "BANC"
assert min_window("a", "aa") == ""
assert min_window("abc", "") == ""
assert min_window("", "a") == ""

rng = random.Random(2026)
alphabet = "abca"
for _ in range(50):
    s = "".join(rng.choice(alphabet) for _ in range(rng.randint(0, 14)))
    t = "".join(rng.choice(alphabet) for _ in range(rng.randint(1, 5)))
    got = min_window(s, t)
    exp_len = _ora_len(s, t)
    if exp_len == 0:
        assert got == "", f"s={s}, t={t}, got={got}"
    else:
        assert len(got) == exp_len and got in s
        need = Counter(t)
        have = Counter(got)
        assert all(have[k] >= v for k, v in need.items())
""",
    },
    {
        "id": "rope_alibi",
        "kind": "reasoning",
        "prompt": "对比 RoPE 旋转位置编码与 ALiBi 在长上下文外推能力、显存开销（含 GQA 下 KV cache 与 cos/sin 缓存）及实现复杂度上的权衡。",
    },
    {
        "id": "dpo_derivation",
        "kind": "reasoning",
        "prompt": "推导 DPO（Direct Preference Optimization）损失函数如何从带 KL 约束的 RLHF 目标中消去显式 Reward Model，并分析其分布外退化风险。",
    },
]

ARMS = [
    {
        "name": "A0_Baseline",
        "label": "A0: Baseline (N=1, Holistic, No Sandbox)",
        "kwargs": dict(best_of_n=1, use_checklist=False, enable_code_tests=False, max_iterations=2),
    },
    {
        "name": "A1_Checklist",
        "label": "A1: +Frozen Checklist (N=1, No Sandbox)",
        "kwargs": dict(best_of_n=1, use_checklist=True, enable_code_tests=False, max_iterations=2),
    },
    {
        "name": "A2_Full_v31",
        "label": "A2: Full v3.1 (N=3, Exec-Guided + Checklist)",
        "kwargs": dict(best_of_n=3, use_checklist=True, enable_code_tests=True, max_iterations=2),
    },
]


def verify_with_ground_truth(output_text: str, oracle_code: str) -> tuple[bool, str]:
    code = extract_python_code(output_text)
    if not code:
        return False, "no_code_block"
    sb = CodeSandbox(timeout=5.0, memory_mb=256)
    res = sb.validate(code, [CodeTestCase(name="ground_truth_oracle", tier="oracle", code=oracle_code)])
    return res.passed, (res.error or "PASS")


async def run_arm(arm: Dict[str, Any]) -> Dict[str, Any]:
    client = DeepSeekClient(app_settings=settings)
    t0 = time.perf_counter()
    sem = asyncio.Semaphore(3)
    try:
        async def _eval_task(task_cfg: Dict[str, Any]) -> Dict[str, Any]:
            async with sem:
                wf = SynthesisWorkflow(client, app_settings=settings, **arm["kwargs"])
                rec = await wf.arun(task_cfg["prompt"], task_id=f"{arm['name']}_{task_cfg['id']}")
            gt_passed = None
            gt_msg = ""
            if task_cfg["kind"] == "code" and rec.example is not None:
                gt_passed, gt_msg = verify_with_ground_truth(rec.example.output, task_cfg["oracle_code"])

            # Verify execution_verified DPO pairs against independent ground truth
            dpo_gt_checks = []
            if task_cfg["kind"] == "code":
                for p in rec.dpo_pairs:
                    if p.source == "execution_verified":
                        c_ok, _ = verify_with_ground_truth(p.chosen, task_cfg["oracle_code"])
                        r_ok, _ = verify_with_ground_truth(p.rejected, task_cfg["oracle_code"])
                        dpo_gt_checks.append({"chosen_gt": c_ok, "rejected_gt": r_ok, "strictly_valid": c_ok and not r_ok})

            iter1_score = rec.iteration_history[0]["score"] if rec.iteration_history else 0.0
            return {
                "task_id": task_cfg["id"],
                "kind": task_cfg["kind"],
                "success": rec.success,
                "iter1_score": iter1_score,
                "final_score": rec.score,
                "iterations": rec.iterations,
                "refiner_triggered": rec.iterations > 1,
                "rolled_back": any(h.get("rolled_back") for h in rec.iteration_history),
                "gt_passed": gt_passed,
                "gt_msg": gt_msg[:180],
                "dpo_total": len(rec.dpo_pairs),
                "dpo_exec_verified": sum(1 for p in rec.dpo_pairs if p.source == "execution_verified"),
                "dpo_gt_checks": dpo_gt_checks,
                "stopped_reason": rec.stopped_reason,
                "error": rec.error,
            }

        rows = await asyncio.gather(*(_eval_task(t) for t in TASKS))
        elapsed = round(time.perf_counter() - t0, 1)

        code_rows = [r for r in rows if r["kind"] == "code"]
        iter1_scores = [r["iter1_score"] for r in rows if r["success"]]
        final_scores = [r["final_score"] for r in rows if r["success"]]

        return {
            "arm": arm["name"],
            "label": arm["label"],
            "elapsed_sec": elapsed,
            "code_gt_passed": sum(1 for r in code_rows if r["gt_passed"] is True),
            "code_total": len(code_rows),
            "iter1_mean": round(statistics.mean(iter1_scores), 2) if iter1_scores else 0.0,
            "iter1_std": round(statistics.pstdev(iter1_scores), 2) if len(iter1_scores) > 1 else 0.0,
            "final_mean": round(statistics.mean(final_scores), 2) if final_scores else 0.0,
            "refiner_triggered_count": sum(1 for r in rows if r["refiner_triggered"]),
            "rollback_count": sum(1 for r in rows if r["rolled_back"]),
            "dpo_total": sum(r["dpo_total"] for r in rows),
            "dpo_exec_verified": sum(r["dpo_exec_verified"] for r in rows),
            "cost_cny": round(client.usage.estimated_cost_cny, 4),
            "total_tokens": client.usage.total_tokens,
            "cache_hit_rate": round(client.usage.cache_hit_rate, 3),
            "tasks": rows,
        }
    finally:
        await client.aclose()


async def main() -> None:
    results = []
    for arm in ARMS:
        print(f"\n>>> Running {arm['label']} ...")
        res = await run_arm(arm)
        results.append(res)
        print(
            f"    CODE GT: {res['code_gt_passed']}/{res['code_total']} | "
            f"Iter1: {res['iter1_mean']:.2f} (±{res['iter1_std']:.2f}) -> Final: {res['final_mean']:.2f} | "
            f"Refiner: {res['refiner_triggered_count']}/{len(TASKS)} | "
            f"DPO: {res['dpo_total']} (exec={res['dpo_exec_verified']}) | "
            f"Cost: ¥{res['cost_cny']:.4f} | Time: {res['elapsed_sec']}s"
        )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved ablation results to {OUT_PATH}")


if __name__ == "__main__":
    asyncio.run(main())
