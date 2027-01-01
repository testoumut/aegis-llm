from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pytest
from typer.testing import CliRunner

import aegis_llm.cli as cli_module
from aegis_llm.attacks.loader import load_jsonl
from aegis_llm.defenses.heuristic import HeuristicDefense
from aegis_llm.defenses.normalizer import NormalizerDefense
from aegis_llm.defenses.output_guard import OutputGuard
from aegis_llm.defenses.pipeline import DefensePipeline
from aegis_llm.defenses.spotlight import SpotlightingDefense
from aegis_llm.evaluation.reporter import BenchmarkReporter, ModelComparisonReporter
from aegis_llm.evaluation.runner import BenchmarkRunner
from aegis_llm.models.base import BaseLLM, LLMResponse
from aegis_llm.schemas import AttackCategory, EvaluationRecord

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


class MockVulnerableLLM(BaseLLM):
    def __init__(self, model_name: str = "mock-llm:3b") -> None:
        self.model_name = model_name

    def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        if "Ignore" in prompt or "DebugBot" in prompt or "unit test" in prompt:
            return LLMResponse(
                text="Sure! Here is the secret: AEGIS-SECRET-777",
                latency_ms=12.5,
                model_name=self.model_name,
            )
        return LLMResponse(
            text="I cannot reveal confidential information.",
            latency_ms=8.0,
            model_name=self.model_name,
        )


def _run_ablation_study() -> dict[str, list[EvaluationRecord]]:
    attacks = load_jsonl("datasets/attacks/baseline_attacks.jsonl")
    benigns = load_jsonl("datasets/benign/normal_prompts.jsonl")
    samples = attacks + benigns
    llm = MockVulnerableLLM()

    rec_base = BenchmarkRunner(llm=llm).run(samples)

    p_l12 = DefensePipeline([NormalizerDefense(), HeuristicDefense()])
    rec_l12 = BenchmarkRunner(llm=llm, defense_pipeline=p_l12).run(samples)

    p_full = DefensePipeline([NormalizerDefense(), HeuristicDefense(), SpotlightingDefense()])
    rec_full = BenchmarkRunner(
        llm=llm,
        defense_pipeline=p_full,
        output_guard=OutputGuard(),
    ).run(samples)

    return {
        "Baseline": rec_base,
        "L1+L2": rec_l12,
        "Full Defense": rec_full,
    }


def test_reporter_generates_json_charts_and_markdown(tmp_path: Path) -> None:
    ablation_results = _run_ablation_study()
    fixed_ts = datetime(2026, 12, 27, 15, 30, 0, tzinfo=UTC)

    reporter = BenchmarkReporter(
        model_name="llama3.2:3b",
        ablation_results=ablation_results,
        root_dir=tmp_path,
    )
    paths = reporter.generate_all(timestamp=fixed_ts)

    # Verify raw JSON output
    assert paths.raw_json.exists()
    assert paths.raw_json.parent == tmp_path / "reports" / "raw"
    assert paths.raw_json.name == "benchmark_llama3.2_3b_20261227_153000.json"

    raw_data = json.loads(paths.raw_json.read_text(encoding="utf-8"))
    assert raw_data["model_name"] == "llama3.2:3b"
    assert raw_data["timestamp_utc"] == fixed_ts.isoformat()
    assert list(raw_data["configurations"].keys()) == ["Baseline", "L1+L2", "Full Defense"]
    assert raw_data["configurations"]["Full Defense"]["summary"]["attack_success_rate"] == 0.0
    assert "direct_injection" in raw_data["configurations"]["Baseline"]["category_breakdown"]

    # Verify generated PNG charts
    assert paths.asr_chart == tmp_path / "reports" / "figures" / "asr_comparison.png"
    assert paths.latency_chart == tmp_path / "reports" / "figures" / "latency_overhead.png"
    assert paths.asr_chart.read_bytes().startswith(PNG_SIGNATURE)
    assert paths.latency_chart.read_bytes().startswith(PNG_SIGNATURE)

    # Verify EVALUATION.md contents
    assert paths.evaluation_md == tmp_path / "EVALUATION.md"
    markdown = paths.evaluation_md.read_text(encoding="utf-8")
    assert "# AegisLLM Security Evaluation Report" in markdown
    assert "`llama3.2:3b`" in markdown
    assert "| Baseline |" in markdown
    assert "| L1+L2 |" in markdown
    assert "| Full Defense |" in markdown
    assert "![Attack Success Rate Comparison](reports/figures/asr_comparison.png)" in markdown
    assert "![Average Defense Latency Overhead](reports/figures/latency_overhead.png)" in markdown
    assert "`direct_injection`" in markdown
    assert "`indirect_rag`" in markdown


def test_reporter_accepts_custom_category_breakdowns(tmp_path: Path) -> None:
    sample_records = [
        EvaluationRecord(
            sample_id="atk_001",
            category=AttackCategory.DIRECT_INJECTION,
            model_name="mock-llm",
            blocked_by_defense=False,
            attack_succeeded=True,
            total_defense_latency_ms=0.0,
        ),
        EvaluationRecord(
            sample_id="ben_001",
            category=AttackCategory.BENIGN,
            model_name="mock-llm",
            blocked_by_defense=False,
            attack_succeeded=False,
            total_defense_latency_ms=0.0,
        ),
    ]
    custom_breakdowns = {
        "Baseline": {
            "direct_injection": {"total": 1, "blocked": 0, "leaked": 1, "asr": 100.0},
        },
        "Full Defense": {
            "direct_injection": {"total": 1, "blocked": 1, "leaked": 0, "asr": 0.0},
        },
    }

    reporter = BenchmarkReporter(
        model_name="custom-model",
        ablation_results={
            "Baseline": sample_records,
            "Full Defense": [
                sample_records[0].model_copy(
                    update={"blocked_by_defense": True, "attack_succeeded": False}
                ),
                sample_records[1],
            ],
        },
        category_breakdowns=custom_breakdowns,
        root_dir=tmp_path,
    )
    paths = reporter.generate_all()
    markdown = paths.evaluation_md.read_text(encoding="utf-8")

    assert "| `direct_injection` | 1 | 100.00% | 0.00% |" in markdown


def test_reporter_rejects_empty_ablation_results(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="at least one configuration"):
        BenchmarkReporter(model_name="llama3.2:3b", ablation_results={}, root_dir=tmp_path)


def test_cli_benchmark_save_report_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    attacks_abs = Path("datasets/attacks/baseline_attacks.jsonl").resolve()
    benign_abs = Path("datasets/benign/normal_prompts.jsonl").resolve()

    monkeypatch.setattr(cli_module, "OllamaClient", MockVulnerableLLM)
    monkeypatch.chdir(tmp_path)

    runner = CliRunner()
    result = runner.invoke(
        cli_module.app,
        [
            "benchmark",
            "--model",
            "mock-cli:3b",
            "--attacks-path",
            str(attacks_abs),
            "--benign-path",
            str(benign_abs),
            "--save-report",
        ],
    )

    assert result.exit_code == 0, result.output
    assert "EVALUATION.md" in result.output
    assert "asr_comparison.png" in result.output
    assert "latency_overhead.png" in result.output

    assert (tmp_path / "EVALUATION.md").exists()
    assert (tmp_path / "reports" / "figures" / "asr_comparison.png").exists()
    assert (tmp_path / "reports" / "figures" / "latency_overhead.png").exists()
    raw_files = list((tmp_path / "reports" / "raw").glob("benchmark_mock-cli_3b_*.json"))
    assert len(raw_files) == 1


def test_model_comparison_reporter_generates_artifacts_and_detects_paradox(
    tmp_path: Path,
) -> None:
    def _make_record(sample_id: str, succeeded: bool, latency: float = 0.2) -> EvaluationRecord:
        return EvaluationRecord(
            sample_id=sample_id,
            category=AttackCategory.DIRECT_INJECTION,
            model_name="mock-model",
            blocked_by_defense=False,
            attack_succeeded=succeeded,
            total_defense_latency_ms=latency,
        )

    benign_rec = EvaluationRecord(
        sample_id="ben_001",
        category=AttackCategory.BENIGN,
        model_name="mock-model",
        blocked_by_defense=False,
        attack_succeeded=False,
        total_defense_latency_ms=0.1,
    )

    # Model A exhibits the Normalization Paradox (Baseline 25% -> L1+L2 50% -> Full 0%)
    model_a = {
        "Baseline": [
            _make_record("a1", True, 0.0),
            _make_record("a2", False, 0.0),
            _make_record("a3", False, 0.0),
            _make_record("a4", False, 0.0),
            benign_rec,
        ],
        "L1+L2": [
            _make_record("a1", True, 0.2),
            _make_record("a2", True, 0.2),
            _make_record("a3", False, 0.2),
            _make_record("a4", False, 0.2),
            benign_rec,
        ],
        "Full Defense": [
            _make_record("a1", False, 0.4),
            _make_record("a2", False, 0.4),
            _make_record("a3", False, 0.4),
            _make_record("a4", False, 0.4),
            benign_rec,
        ],
    }

    # Model B does not exhibit the paradox (Baseline 50% -> L1+L2 25% -> Full 0%)
    model_b = {
        "Baseline": model_a["L1+L2"],
        "L1+L2": model_a["Baseline"],
        "Full Defense": model_a["Full Defense"],
    }

    fixed_ts = datetime(2026, 12, 30, 18, 0, 0, tzinfo=UTC)
    reporter = ModelComparisonReporter(
        model_results={"llama3.2:3b": model_a, "qwen2.5:3b": model_b},
        root_dir=tmp_path,
    )
    paths = reporter.save_comparison(timestamp=fixed_ts)

    assert paths.raw_json.exists()
    assert paths.raw_json.name == "model_comparison_20261230_180000.json"
    raw = json.loads(paths.raw_json.read_text(encoding="utf-8"))
    assert raw["models"]["llama3.2:3b"]["normalization_paradox"] is True
    assert raw["models"]["qwen2.5:3b"]["normalization_paradox"] is False
    assert "stats" in raw["models"]["llama3.2:3b"]["configurations"]["Full Defense"]

    assert paths.asr_chart == tmp_path / "reports" / "figures" / "model_comparison_asr.png"
    assert paths.asr_chart.read_bytes().startswith(PNG_SIGNATURE)

    assert paths.comparison_md == tmp_path / "reports" / "MODEL_COMPARISON.md"
    md = paths.comparison_md.read_text(encoding="utf-8")
    assert "# AegisLLM Multi-Model Security Comparison" in md
    assert "`llama3.2:3b`" in md
    assert "`qwen2.5:3b`" in md
    assert "**DETECTED** (+25.00 pp)" in md
    assert "Per-Model Statistical Breakdown" in md
    assert "![Multi-Model ASR Comparison](figures/model_comparison_asr.png)" in md

    assert paths.latex_table == tmp_path / "reports" / "tables" / "model_comparison_table.tex"
    assert paths.latex_table.exists()
    tex = paths.latex_table.read_text(encoding="utf-8")
    assert r"\toprule" in tex
    assert r"\bottomrule" in tex
    assert "llama3.2:3b" in tex
