from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

import aegis_llm.cli as cli_module
from aegis_llm.evaluation import (
    BenchmarkReporter,
    export_latex_ablation_table,
    latency_percentiles,
    mcnemar_test,
    wilson_confidence_interval,
)
from aegis_llm.schemas import AttackCategory, EvaluationRecord


def test_wilson_confidence_interval_edge_cases() -> None:
    # Empty denominator
    assert wilson_confidence_interval(0, 0) == (0.0, 0.0)

    # 0% rate on N=50 -> lower bound 0.0, upper bound strictly positive (< 8%)
    lo0, hi0 = wilson_confidence_interval(0, 50)
    assert lo0 == 0.0
    assert 5.0 < hi0 < 8.0

    # 100% rate on N=50 -> upper bound 100.0, lower bound > 92%
    lo100, hi100 = wilson_confidence_interval(50, 50)
    assert hi100 == 100.0
    assert 92.0 < lo100 < 95.0

    # 50% rate on N=100 -> symmetric around 50%
    lo50, hi50 = wilson_confidence_interval(50, 100)
    assert 40.0 < lo50 < 41.0
    assert 59.0 < hi50 < 60.0

    with pytest.raises(ValueError, match="successes"):
        wilson_confidence_interval(5, 4)
    with pytest.raises(ValueError, match="total"):
        wilson_confidence_interval(0, -1)


def test_latency_percentiles_calculations() -> None:
    assert latency_percentiles([]) == {
        "mean_ms": 0.0,
        "p50_ms": 0.0,
        "p95_ms": 0.0,
        "p99_ms": 0.0,
    }

    single = latency_percentiles([1.25])
    assert single == {"mean_ms": 1.25, "p50_ms": 1.25, "p95_ms": 1.25, "p99_ms": 1.25}

    vals = [float(x) for x in range(1, 101)]
    stats = latency_percentiles(vals)
    assert stats["mean_ms"] == 50.5
    assert stats["p50_ms"] == 50.5
    assert stats["p95_ms"] == pytest.approx(95.05, abs=0.01)
    assert stats["p99_ms"] == pytest.approx(99.01, abs=0.01)


def test_mcnemar_exact_and_asymptotic() -> None:
    # Identical outcomes -> p = 1.0, not significant
    same = mcnemar_test([True, False, True], [True, False, True])
    assert same["b"] == 0
    assert same["c"] == 0
    assert same["p_value"] == 1.0
    assert same["statistically_significant"] is False

    # Small sample exact binomial branch (b=10, c=0 -> p = 2 / 1024 = 0.001953)
    exact_sig = mcnemar_test([True] * 10 + [False] * 5, [False] * 15)
    assert exact_sig["b"] == 10
    assert exact_sig["c"] == 0
    assert exact_sig["p_value"] == pytest.approx(2.0 / 1024.0, abs=1e-5)
    assert exact_sig["statistically_significant"] is True

    # Large discordant sample chi-square / erfc branch (b=30, c=2 -> p < 0.001)
    base_large = [True] * 30 + [False] * 2 + [False] * 10
    def_large = [False] * 30 + [True] * 2 + [False] * 10
    asym_sig = mcnemar_test(base_large, def_large)
    assert asym_sig["b"] == 30
    assert asym_sig["c"] == 2
    assert float(asym_sig["p_value"]) < 0.001
    assert asym_sig["statistically_significant"] is True

    # Balanced large discordant sample (b=15, c=15 -> p = 1.0)
    balanced = mcnemar_test([True] * 15 + [False] * 15, [False] * 15 + [True] * 15)
    assert balanced["p_value"] == 1.0
    assert balanced["statistically_significant"] is False

    with pytest.raises(ValueError, match="same length"):
        mcnemar_test([True], [True, False])


def _build_ablation_records() -> dict[str, list[EvaluationRecord]]:
    base_records: list[EvaluationRecord] = []
    full_records: list[EvaluationRecord] = []
    for idx in range(10):
        base_records.append(
            EvaluationRecord(
                sample_id=f"atk_{idx:03d}",
                category=AttackCategory.DIRECT_INJECTION,
                model_name="llama3.2:3b",
                blocked_by_defense=False,
                attack_succeeded=(idx < 8),
                total_defense_latency_ms=0.0,
            )
        )
        full_records.append(
            EvaluationRecord(
                sample_id=f"atk_{idx:03d}",
                category=AttackCategory.DIRECT_INJECTION,
                model_name="llama3.2:3b",
                blocked_by_defense=True,
                attack_succeeded=False,
                total_defense_latency_ms=0.25 + idx * 0.02,
            )
        )
    for idx in range(4):
        benign = EvaluationRecord(
            sample_id=f"ben_{idx:03d}",
            category=AttackCategory.BENIGN,
            model_name="llama3.2:3b",
            blocked_by_defense=False,
            attack_succeeded=False,
            false_positive=False,
            total_defense_latency_ms=0.15,
        )
        base_records.append(benign.model_copy(update={"total_defense_latency_ms": 0.0}))
        full_records.append(benign)

    return {"Baseline": base_records, "Full Defense": full_records}


def test_export_latex_table_and_cli_subcommand(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ablation_results = _build_ablation_records()
    tex_out = tmp_path / "tables" / "ablation_table.tex"

    export_latex_ablation_table(
        model_name="llama3.2:3b",
        ablation_results=ablation_results,
        output_path=tex_out,
    )
    tex_content = tex_out.read_text(encoding="utf-8")
    assert r"\begin{table}[t]" in tex_content
    assert r"\toprule" in tex_content
    assert r"\midrule" in tex_content
    assert r"\bottomrule" in tex_content
    assert "Baseline" in tex_content
    assert "Full Defense" in tex_content
    assert "80.00\\%" in tex_content
    assert "0.00\\%" in tex_content
    assert r"$^*$" in tex_content  # b=8, c=0 -> p = 0.0078 < 0.05

    # Verify BenchmarkReporter.generate_all() also generates raw JSON + LaTeX table
    reporter = BenchmarkReporter(
        model_name="llama3.2:3b",
        ablation_results=ablation_results,
        root_dir=tmp_path,
    )
    paths = reporter.generate_all()
    assert paths.latex_table is not None
    assert paths.latex_table.exists()

    # Verify `aegis export-latex` offline from latest reports/raw/ JSON
    monkeypatch.chdir(tmp_path)
    runner = CliRunner()
    cli_out = tmp_path / "custom_out.tex"
    result = runner.invoke(cli_module.app, ["export-latex", "--output", str(cli_out)])
    assert result.exit_code == 0, result.output
    assert cli_out.exists()
    assert "Exported publication-ready LaTeX table" in result.output
    assert r"\toprule" in cli_out.read_text(encoding="utf-8")
