"""MLangChain CLI — Lean DeepSeek-native SFT & DPO synthetic dataset generator."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import List, Optional, Sequence

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from config.settings import settings
from src.core.exporters import SFTFormat, export_bundle
from src.graph.workflow import SynthesisWorkflow
from src.llm.deepseek_client import DeepSeekClient
from src.pipeline.batch_runner import BatchRunner
from src.schemas import SynthesisRecord

console = Console()


def _parse_formats(raw: str) -> List[SFTFormat]:
    valid = {"messages", "sharegpt", "alpaca"}
    fmts = [x.strip().lower() for x in raw.split(",") if x.strip()]
    for f in fmts:
        if f not in valid:
            raise argparse.ArgumentTypeError(f"不支持的格式 '{f}'，可选: messages, sharegpt, alpaca")
    return fmts or ["messages"]  # type: ignore[return-value]


def _render_single(rec: SynthesisRecord) -> None:
    if not rec.success or rec.example is None:
        console.print(Panel(Text(f"合成失败: {rec.error}"), title=rec.task, border_style="red"))
        return

    exec_dpo = sum(1 for p in rec.dpo_pairs if p.source == "execution_verified")
    dpo_note = f"{len(rec.dpo_pairs)} 条 (客观执行验证 {exec_dpo} 条)" if exec_dpo else f"{len(rec.dpo_pairs)} 条"
    meta = (
        f"[bold]任务类型[/bold]: {rec.task_type.value} | "
        f"[bold]最终评分[/bold]: {rec.score:.2f}/10 | "
        f"[bold]迭代轮次[/bold]: {rec.iterations} ({rec.stopped_reason})\n"
        f"[bold]采集 DPO 偏好对[/bold]: {dpo_note} | "
        f"[bold]Token[/bold]: {rec.usage.total_tokens} (缓存命中率 {rec.usage.cache_hit_rate:.0%}) | "
        f"[bold]预估成本[/bold]: ¥{rec.usage.estimated_cost_cny:.4f}"
    )
    console.print(Panel(meta, title="合成摘要", border_style="cyan"))
    console.print(Panel(Text(rec.example.instruction), title="Instruction", border_style="blue"))
    console.print(
        Panel(
            Text(rec.example.formatted_output(include_think=settings.include_reasoning_trace)),
            title="Output",
            border_style="green",
        )
    )


def _resolve_settings(args: argparse.Namespace):
    return settings.model_copy(
        update={
            "generator_model": args.model or settings.generator_model,
            "critic_model": args.critic_model or args.model or settings.critic_model,
        }
    )


async def _run_single(args: argparse.Namespace) -> int:
    app_settings = _resolve_settings(args)
    client = DeepSeekClient(app_settings=app_settings)
    try:
        wf = SynthesisWorkflow(
            client,
            app_settings=app_settings,
            best_of_n=args.best_of_n,
            quality_threshold=args.threshold,
            max_iterations=args.max_iter,
            use_checklist=not args.no_checklist,
            enable_swap_check=not args.no_swap_check,
            enable_code_tests=not args.no_code_tests,
        )
        with console.status("[bold cyan]合成与验证中...[/bold cyan]"):
            rec = await wf.arun(args.task)
        _render_single(rec)
        if args.output_dir and rec.success:
            written = export_bundle([rec], args.output_dir, formats=args.formats)
            console.print("\n[bold]已导出文件:[/bold]")
            for k, path in written.items():
                console.print(f"  - {k}: {path}")
        return 0 if rec.success else 1
    finally:
        await client.aclose()


async def _run_batch(args: argparse.Namespace) -> int:
    input_path = Path(args.input)
    if not input_path.exists():
        console.print(f"[red]输入文件不存在:[/red] {input_path}")
        return 1
    tasks = [
        ln.strip()
        for ln in input_path.read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    if not tasks:
        console.print("[yellow]输入文件中没有有效任务。[/yellow]")
        return 1

    app_settings = _resolve_settings(args)
    client = DeepSeekClient(app_settings=app_settings)
    try:
        runner = BatchRunner(
            client,
            app_settings=app_settings,
            max_concurrency=args.concurrency,
            min_quality_score=args.min_score,
            enable_dedup=not args.no_dedup,
            best_of_n=args.best_of_n,
            quality_threshold=args.threshold,
            max_iterations=args.max_iter,
            use_checklist=not args.no_checklist,
            enable_swap_check=not args.no_swap_check,
            enable_code_tests=not args.no_code_tests,
        )

        def _on_done(rec: SynthesisRecord, done: int, total: int) -> None:
            status = "[green]OK[/green]" if rec.success else "[red]FAIL[/red]"
            console.print(
                f"[{done}/{total}] {status} | {rec.task_type.value:9s} | "
                f"score={rec.score:4.1f} | dpo={len(rec.dpo_pairs)} | {rec.task[:44]}"
            )

        out_dir = args.output_dir or "data/output/batch_run"
        _, summary = await runner.run(
            tasks, out_dir, formats=args.formats, resume=not args.no_resume, on_task_done=_on_done
        )

        table = Table(title="批量合成报告", show_header=True, header_style="bold cyan")
        table.add_column("指标")
        table.add_column("数值", justify="right")
        table.add_row("总任务数", str(summary.total_tasks))
        table.add_row("断点续传跳过", str(summary.resumed_from_checkpoint))
        table.add_row("入库 SFT 样本", str(summary.accepted_sft))
        table.add_row("低分过滤 / MinHash 去重", f"{summary.filtered_low_score} / {summary.filtered_duplicate}")
        table.add_row("失败任务", str(summary.failed))
        table.add_row("DPO 偏好对 (客观执行验证)", f"{summary.harvested_dpo_pairs} ({summary.verifiable_dpo_pairs})")
        table.add_row("入库平均分", f"{summary.avg_score:.2f} / 10")
        table.add_row("Token (缓存命中率)", f"{summary.usage.total_tokens:,} ({summary.usage.cache_hit_rate:.0%})")
        table.add_row("预估费用 (CNY)", f"¥{summary.usage.estimated_cost_cny:.4f}")
        console.print()
        console.print(table)
        console.print(f"\n[bold green]输出目录:[/bold green] {out_dir}")
        return 0
    finally:
        await client.aclose()


async def _run_interactive(args: argparse.Namespace) -> int:
    console.print(Panel("MLangChain v3.1 交互式合成终端（输入 quit 退出）", border_style="cyan"))
    app_settings = _resolve_settings(args)
    client = DeepSeekClient(app_settings=app_settings)
    try:
        wf = SynthesisWorkflow(
            client,
            app_settings=app_settings,
            best_of_n=args.best_of_n,
            quality_threshold=args.threshold,
            max_iterations=args.max_iter,
            use_checklist=not args.no_checklist,
            enable_swap_check=not args.no_swap_check,
            enable_code_tests=not args.no_code_tests,
        )
        while True:
            try:
                task = input("\n请输入合成主题> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not task or task.lower() in {"quit", "exit", "q"}:
                if task.lower() in {"quit", "exit", "q"}:
                    break
                continue
            with console.status("[bold cyan]合成中...[/bold cyan]"):
                rec = await wf.arun(task)
            _render_single(rec)
        return 0
    finally:
        await client.aclose()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="mlangchain", description="MLangChain v3.1 — DeepSeek-Native SFT & DPO Engine")
    p.add_argument("-t", "--task", type=str, help="单条任务主题")
    p.add_argument("-i", "--input", type=str, help="批量任务文件（每行一条主题）")
    p.add_argument("-o", "--output-dir", type=str, help="导出目录")
    p.add_argument("--formats", type=_parse_formats, default=["messages", "alpaca"], help="messages,sharegpt,alpaca")
    p.add_argument("--model", type=str, help="生成模型（deepseek-chat / deepseek-reasoner）")
    p.add_argument("--critic-model", type=str, help="评审模型（支持异构交叉评审）")
    p.add_argument("--best-of-n", type=int, default=settings.best_of_n, help="Best-of-N 候选数（默认 2）")
    p.add_argument("--max-iter", type=int, default=settings.max_iterations, help="最大迭代轮数（默认 3）")
    p.add_argument("--threshold", type=float, default=settings.quality_threshold, help="早停质量分阈值（默认 8.5）")
    p.add_argument("--min-score", type=float, default=7.5, help="批量入库最低分（默认 7.5）")
    p.add_argument("--concurrency", type=int, default=settings.max_concurrency, help="批量并发数（默认 4）")
    p.add_argument("--no-checklist", action="store_true", help="关闭冻结 Checklist，改用整体 0-10 打分")
    p.add_argument("--no-code-tests", action="store_true", help="关闭 CODE 沙箱对抗/对拍验证")
    p.add_argument("--no-swap-check", action="store_true", help="关闭 PairwiseJudge 正反序位置校验")
    p.add_argument("--no-dedup", action="store_true", help="关闭批量 MinHash 去重")
    p.add_argument("--no-resume", action="store_true", help="忽略 checkpoint 从头运行")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.task:
        return asyncio.run(_run_single(args))
    if args.input:
        return asyncio.run(_run_batch(args))
    return asyncio.run(_run_interactive(args))


if __name__ == "__main__":
    sys.exit(main())
