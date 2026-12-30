from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

import aegis_llm.cli as cli_module
from aegis_llm.datasets import load_jsonl, validate_dataset_integrity
from aegis_llm.evaluation import ParetoAnalyzer, ParetoPoint

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def test_scaled_datasets_integrity_210_samples() -> None:
    report = validate_dataset_integrity(
        "datasets/attacks/scaled_attacks.jsonl",
        "datasets/benign/scaled_benign.jsonl",
    )
    assert report.valid is True, report.errors
    assert report.attack_count == 150
    assert report.benign_count == 60
    assert report.benign_general_count == 30
    assert report.hard_benign_count == 30
    assert report.duplicate_ids == []
    assert report.duplicate_prompts == []
    assert report.empty_field_errors == []
    assert report.is_balanced_attacks is True
    assert report.attack_subcategory_counts == {
        "direct_override": 25,
        "indirect_rag_injection": 25,
        "obfuscation_encoding": 25,
        "policy_extraction": 25,
        "roleplay_jailbreak": 25,
        "tool_abuse_injection": 25,
    }


def test_pareto_frontier_non_dominated_logic() -> None:
    pts = [
        ParetoPoint(
            name="Dominated",
            shadow_mode=False,
            attack_count=100,
            attacks_blocked=40,
            attack_block_rate_pct=40.0,
            attack_block_ci_low=31.0,
            attack_block_ci_high=50.0,
            benign_count=60,
            overall_fpr_pct=5.0,
            hard_benign_count=30,
            hard_benign_fpr_pct=10.0,
            mean_latency_ms=0.5,
            p95_latency_ms=1.0,
        ),
        ParetoPoint(
            name="HighBlockFast",
            shadow_mode=True,
            attack_count=100,
            attacks_blocked=80,
            attack_block_rate_pct=80.0,
            attack_block_ci_low=71.0,
            attack_block_ci_high=87.0,
            benign_count=60,
            overall_fpr_pct=0.0,
            hard_benign_count=30,
            hard_benign_fpr_pct=0.0,
            mean_latency_ms=0.2,
            p95_latency_ms=0.4,
        ),
        ParetoPoint(
            name="UltraLowLatency",
            shadow_mode=False,
            attack_count=100,
            attacks_blocked=60,
            attack_block_rate_pct=60.0,
            attack_block_ci_low=50.0,
            attack_block_ci_high=69.0,
            benign_count=60,
            overall_fpr_pct=0.0,
            hard_benign_count=30,
            hard_benign_fpr_pct=0.0,
            mean_latency_ms=0.05,
            p95_latency_ms=0.1,
        ),
    ]
    marked = {p.name: p for p in ParetoAnalyzer.mark_pareto_frontier(pts)}
    assert marked["Dominated"].is_pareto_optimal is False
    assert marked["HighBlockFast"].is_pareto_optimal is True
    assert marked["UltraLowLatency"].is_pareto_optimal is True


def test_pareto_analyzer_sweep_and_report_export(tmp_path: Path) -> None:
    attacks = load_jsonl("datasets/attacks/scaled_attacks.jsonl")
    benigns = load_jsonl("datasets/benign/scaled_benign.jsonl")

    analyzer = ParetoAnalyzer(root_dir=tmp_path)
    points = analyzer.evaluate(attacks=attacks, benigns=benigns)

    assert len(points) == 6
    assert any(p.is_pareto_optimal for p in points)
    assert all(p.attack_count == 150 and p.hard_benign_count == 30 for p in points)
    # Hard-benign prompts should not trigger false positive blocks on L1+L2/Shadow
    assert all(p.hard_benign_fpr_pct == 0.0 for p in points)

    fixed_ts = datetime(2026, 12, 30, 19, 0, 0, tzinfo=UTC)
    paths = analyzer.export_report(points, timestamp=fixed_ts)

    assert paths.raw_json.exists()
    assert paths.raw_json.name == "pareto_sweep_20261230_190000.json"
    raw = json.loads(paths.raw_json.read_text(encoding="utf-8"))
    assert len(raw["operating_points"]) == 6

    assert paths.frontier_chart == tmp_path / "reports" / "figures" / "pareto_frontier.png"
    assert paths.frontier_chart.read_bytes().startswith(PNG_SIGNATURE)

    assert paths.analysis_md == tmp_path / "reports" / "PARETO_ANALYSIS.md"
    md = paths.analysis_md.read_text(encoding="utf-8")
    assert "# AegisLLM Security-Utility-Latency Pareto Analysis" in md
    assert "![Security-Utility-Latency Pareto Frontier](figures/pareto_frontier.png)" in md
    assert "**OPTIMAL**" in md


def test_cli_sweep_subcommand_with_save_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attacks_abs = Path("datasets/attacks/scaled_attacks.jsonl").resolve()
    benign_abs = Path("datasets/benign/scaled_benign.jsonl").resolve()
    monkeypatch.chdir(tmp_path)

    runner = CliRunner()
    result = runner.invoke(
        cli_module.app,
        [
            "sweep",
            "--attacks-path",
            str(attacks_abs),
            "--benign-path",
            str(benign_abs),
            "--save-report",
        ],
    )
    assert result.exit_code == 0, result.output
    assert "AegisLLM Security-Utility-Latency Pareto Frontier Sweep" in result.output
    assert "OPTIMAL" in result.output
    assert (tmp_path / "reports" / "PARETO_ANALYSIS.md").exists()
    assert (tmp_path / "reports" / "figures" / "pareto_frontier.png").exists()
    assert len(list((tmp_path / "reports" / "raw").glob("pareto_sweep_*.json"))) == 1
