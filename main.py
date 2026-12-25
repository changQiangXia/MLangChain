"""MLangChain CLI — DeepSeek-native SFT & DPO synthetic dataset generator."""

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
from src.core.local_context import LocalContextRetriever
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


def _render_single_record(rec: SynthesisRecord) -> None:
    if not rec.success or rec.example is None:
        console.print(Panel(f"[red]合成失败[/red]: {rec.error}", title=rec.original_task))
        return

    exec_dpo = sum(1 for p in rec.dpo_pairs if p.source == "execution_verified")
    dpo_note = (
        f"{len(rec.dpo_pairs)} 条 (其中客观执行验证 {exec_dpo} 条)"
        if exec_dpo
        else f"{len(rec.dpo_pairs)} 条"
    )
    meta = (
        f"[bold]任务类型[/bold]: {rec.task_type.value} | "
        f"[bold]最终评分[/bold]: {rec.score:.2f}/10 | "
        f"[bold]迭代轮次[/bold]: {rec.iterations} ({rec.stopped_reason})\n"
        f"[bold]采集 DPO 偏好对[/bold]: {dpo_note} | "
        f"[bold]Token[/bold]: {rec.usage.total_tokens} (缓存命中率 {rec.usage.cache_hit_rate:.0%}) | "
        f"[bold]预估成本[/bold]: ¥{rec.usage.estimated_cost_cny:.4f}"
    )
    console.print(Panel(meta, title="合成摘要", border_style="cyan"))
    if rec.evolved_task != rec.original_task:
        console.print(f"[dim]原始种子:[/dim] {rec.original_task}")
        console.print(f"[bold green]进化指令:[/bold green] {rec.evolved_task}\n")
    console.print(Panel(Text(rec.example.instruction), title="Instruction", border_style="blue"))
    console.print(
        Panel(
            Text(rec.example.formatted_output(include_think=settings.include_reasoning_trace)),
            title="Output",
            border_style="green",
        )
    )


async def _run_single(args: argparse.Namespace) -> int:
    retriever = (
        LocalContextRetriever.from_path(args.knowledge_dir) if args.knowledge_dir else None
    )
    app_settings = settings.model_copy(
        update={
            "generator_model": args.model or settings.generator_model,
            "critic_model": args.critic_model or args.model or settings.critic_model,
        }
    )
    client = DeepSeekClient(app_settings=app_settings)
    try:
        wf = SynthesisWorkflow(
            client,
            app_settings=app_settings,
            local_retriever=retriever,
            best_of_n=args.best_of_n,
            quality_threshold=args.threshold,
            max_iterations=args.max_iter,
            enable_evolution=not args.no_evolve,
            enable_swap_check=not args.no_swap_check,
        )
        with console.status("[bold cyan]正在执行多智能体合成与验证...[/bold cyan]"):
            rec = await wf.arun(args.task)
        _render_single_record(rec)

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

    retriever = (
        LocalContextRetriever.from_path(args.knowledge_dir) if args.knowledge_dir else None
    )
    app_settings = settings.model_copy(
        update={
            "generator_model": args.model or settings.generator_model,
            "critic_model": args.critic_model or args.model or settings.critic_model,
        }
    )
    client = DeepSeekClient(app_settings=app_settings)
    try:
        runner = BatchRunner(
            client,
            app_settings=app_settings,
            local_retriever=retriever,
            max_concurrency=args.concurrency,
            min_quality_score=args.min_score,
            enable_dedup=not args.no_dedup,
            best_of_n=args.best_of_n,
            quality_threshold=args.threshold,
            max_iterations=args.max_iter,
            enable_evolution=not args.no_evolve,
            enable_swap_check=not args.no_swap_check,
        )

        def _on_done(rec: SynthesisRecord, done: int, total: int) -> None:
            status = "[green]OK[/green]" if rec.success else "[red]FAIL[/red]"
            console.print(
                f"[{done}/{total}] {status} | {rec.task_type.value:11s} | "
                f"score={rec.score:4.1f} | dpo={len(rec.dpo_pairs)} | {rec.original_task[:42]}"
            )

        out_dir = args.output_dir or "data/output/batch_run"
        _, summary = await runner.run(
            tasks,
            out_dir,
            formats=args.formats,
            resume=not args.no_resume,
            on_task_done=_on_done,
        )

        table = Table(title="批量合成报告", show_header=True, header_style="bold cyan")
        table.add_column("指标")
        table.add_column("数值", justify="right")
        table.add_row("总任务数", str(summary.total_tasks))
        table.add_row("断点续传跳过", str(summary.resumed_from_checkpoint))
        table.add_row("入库 SFT 样本", str(summary.accepted_sft))
        table.add_row("低分过滤", str(summary.filtered_low_score))
        table.add_row("MinHash 去重过滤", str(summary.filtered_duplicate))
        table.add_row("失败任务", str(summary.failed))
        table.add_row(
            "同步采集 DPO 偏好对",
            f"{summary.harvested_dpo_pairs} (客观执行验证: {summary.verifiable_dpo_pairs})",
        )
        table.add_row("入库平均分", f"{summary.avg_score:.2f} / 10")
        table.add_row(
            "Token 总计 (缓存命中率)",
            f"{summary.usage.total_tokens:,} ({summary.usage.cache_hit_rate:.0%})",
        )
        table.add_row("预估费用 (CNY)", f"¥{summary.usage.estimated_cost_cny:.4f}")
        console.print()
        console.print(table)
        console.print(f"\n[bold green]输出目录:[/bold green] {out_dir}")
        return 0
    finally:
        await client.aclose()


async def _run_interactive(args: argparse.Namespace) -> int:
    console.print(
        Panel(
            "MLangChain v3.0 交互式合成终端（DeepSeek-Native SFT & DPO Engine）\n"
            "直接输入任务主题即可生成并验证；输入 quit / exit 退出。",
            border_style="cyan",
        )
    )
    app_settings = settings.model_copy(
        update={
            "generator_model": args.model or settings.generator_model,
            "critic_model": args.critic_model or args.model or settings.critic_model,
        }
    )
    retriever = (
        LocalContextRetriever.from_path(args.knowledge_dir) if args.knowledge_dir else None
    )
    client = DeepSeekClient(app_settings=app_settings)
    try:
        wf = SynthesisWorkflow(
            client,
            app_settings=app_settings,
            local_retriever=retriever,
            best_of_n=args.best_of_n,
            quality_threshold=args.threshold,
            max_iterations=args.max_iter,
            enable_evolution=not args.no_evolve,
            enable_swap_check=not args.no_swap_check,
        )
        while True:
            try:
                task = input("\n请输入合成主题> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if not task:
                continue
            if task.lower() in {"quit", "exit", "q"}:
                break
            with console.status("[bold cyan]合成中...[/bold cyan]"):
                rec = await wf.arun(task)
            _render_single_record(rec)
        return 0
    finally:
        await client.aclose()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mlangchain",
        description="MLangChain v3.0 — DeepSeek-Native Synthetic SFT & DPO Data Engine",
    )
    parser.add_argument("-t", "--task", type=str, help="单条任务主题")
    parser.add_argument("-i", "--input", type=str, help="批量任务文件（每行一条主题）")
    parser.add_argument("-o", "--output-dir", type=str, help="导出目录（默认批量输出到 data/output/batch_run）")
    parser.add_argument(
        "--formats",
        type=_parse_formats,
        default=["messages", "alpaca"],
        help="SFT 导出格式，逗号分隔：messages,sharegpt,alpaca（默认 messages,alpaca）",
    )
    parser.add_argument("--model", type=str, help="生成模型（默认读取 GENERATOR_MODEL，如 deepseek-chat / deepseek-reasoner）")
    parser.add_argument("--critic-model", type=str, help="评审模型（默认读取 CRITIC_MODEL）")
    parser.add_argument("--best-of-n", type=int, default=settings.best_of_n, help="Best-of-N 初始候选数（默认 2）")
    parser.add_argument("--max-iter", type=int, default=settings.max_iterations, help="最大评审-优化轮数（默认 3）")
    parser.add_argument("--threshold", type=float, default=settings.quality_threshold, help="早停质量分阈值（默认 8.5）")
    parser.add_argument("--min-score", type=float, default=7.5, help="批量入库最低分（默认 7.5）")
    parser.add_argument("--concurrency", type=int, default=settings.max_concurrency, help="批量异步并发数（默认 4）")
    parser.add_argument("--knowledge-dir", type=str, help="可选本地参考文档文件/目录（零成本 BM25 知识注入）")
    parser.add_argument("--no-evolve", action="store_true", help="关闭 Evol-Instruct 预进化")
    parser.add_argument("--no-swap-check", action="store_true", help="关闭 Best-of-N 正反序位置偏置校验")
    parser.add_argument("--no-dedup", action="store_true", help="关闭批量 MinHash 去重")
    parser.add_argument("--no-resume", action="store_true", help="忽略断点续传 checkpoint，重新生成")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.task:
        return asyncio.run(_run_single(args))
    if args.input:
        return asyncio.run(_run_batch(args))
    return asyncio.run(_run_interactive(args))


if __name__ == "__main__":
    sys.exit(main())
