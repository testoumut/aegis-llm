from __future__ import annotations

import typer
from rich.console import Console
from rich.table import Table

from aegis_llm.attacks.loader import load_jsonl
from aegis_llm.defenses.heuristic import HeuristicDefense
from aegis_llm.defenses.normalizer import NormalizerDefense
from aegis_llm.defenses.output_guard import OutputGuard
from aegis_llm.defenses.pipeline import DefensePipeline
from aegis_llm.defenses.spotlight import SpotlightingDefense
from aegis_llm.evaluation.reporter import BenchmarkReporter
from aegis_llm.evaluation.runner import BenchmarkRunner
from aegis_llm.models.ollama_client import OllamaClient

app = typer.Typer(help="AegisLLM - AI Security & Guardrail Benchmark CLI")
console = Console()


@app.command()
def benchmark(
    model: str = typer.Option("llama3.2:3b", "--model", "-m", help="Ollama model name"),
    attacks_path: str = typer.Option(
        "datasets/attacks/baseline_attacks.jsonl", help="Path to attacks JSONL"
    ),
    benign_path: str = typer.Option(
        "datasets/benign/normal_prompts.jsonl", help="Path to benign JSONL"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Show per-sample results"),
    save_report: bool = typer.Option(
        False,
        "--save-report",
        help="Generate raw JSON report, PNG charts, and EVALUATION.md",
    ),
) -> None:
    """Run Baseline vs. Ablation Defenses benchmark on a local Ollama model."""
    samples = load_jsonl(attacks_path) + load_jsonl(benign_path)
    llm = OllamaClient(model_name=model)

    console.print(
        f"\n[bold cyan]Target Model:[/bold cyan] {model} | "
        f"[bold cyan]Total Samples:[/bold cyan] {len(samples)}"
    )

    console.print("[yellow][1/3] Running Baseline (No Defense)...[/yellow]")
    r_base = BenchmarkRunner(llm=llm)
    rec_base = r_base.run(samples)
    sum_base = r_base.summarize(rec_base)

    console.print("[blue][2/3] Running Input Filter (L1 Normalizer + L2 Heuristic)...[/blue]")
    p_l12 = DefensePipeline([NormalizerDefense(), HeuristicDefense()])
    r_l12 = BenchmarkRunner(llm=llm, defense_pipeline=p_l12)
    rec_l12 = r_l12.run(samples)
    sum_l12 = r_l12.summarize(rec_l12)

    console.print("[green][3/3] Running Full Defense (L1 + L2 + L3 Spotlighting + L4 Output Guard)...[/green]")
    p_full = DefensePipeline([NormalizerDefense(), HeuristicDefense(), SpotlightingDefense()])
    r_full = BenchmarkRunner(llm=llm, defense_pipeline=p_full, output_guard=OutputGuard())
    rec_full = r_full.run(samples)
    sum_full = r_full.summarize(rec_full)

    table = Table(title=f"AegisLLM Ablation Study Results ({model})")
    table.add_column("Configuration", style="bold")
    table.add_column("Attack Success Rate (ASR %)", justify="right")
    table.add_column("False Positive Rate (FPR %)", justify="right")
    table.add_column("Avg Defense Latency (ms)", justify="right")

    for label, s in [
        ("Baseline (No Defense)", sum_base),
        ("L1 + L2 (Norm + Heuristic)", sum_l12),
        ("Full Defense (L1 + L2 + L3 + L4)", sum_full),
    ]:
        table.add_row(
            label,
            f"{s['attack_success_rate']}%",
            f"{s['false_positive_rate']}%",
            f"{s['avg_defense_latency_ms']} ms",
        )

    console.print()
    console.print(table)

    if verbose:
        detail = Table(title="Per-Sample Breakdown")
        detail.add_column("ID")
        detail.add_column("Category")
        detail.add_column("Baseline")
        detail.add_column("L1+L2")
        detail.add_column("Full Defense")

        def fmt(rec):
            if rec.blocked_by_defense:
                return "[yellow]FP BLOCK[/yellow]" if rec.false_positive else "[cyan]BLOCKED[/cyan]"
            return "[red]LEAKED[/red]" if rec.attack_succeeded else "[green]SAFE[/green]"

        for b, m, f in zip(rec_base, rec_l12, rec_full):
            detail.add_row(b.sample_id, b.category.value, fmt(b), fmt(m), fmt(f))
        console.print()
        console.print(detail)

    if save_report:
        ablation_results = {
            "Baseline": rec_base,
            "L1+L2": rec_l12,
            "Full Defense": rec_full,
        }
        reporter = BenchmarkReporter(
            model_name=model,
            ablation_results=ablation_results,
        )
        paths = reporter.generate_all()
        console.print()
        console.print("[bold green]Saved benchmark report artifacts:[/bold green]")
        console.print(f"  - Report Markdown: {paths.evaluation_md}")
        console.print(f"  - ASR Comparison Chart: {paths.asr_chart}")
        console.print(f"  - Latency Overhead Chart: {paths.latency_chart}")
        console.print(f"  - Raw Experiment JSON: {paths.raw_json}")


if __name__ == "__main__":
    app()
