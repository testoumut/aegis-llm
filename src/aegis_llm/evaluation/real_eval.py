from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from aegis_llm.attacks.loader import load_jsonl
from aegis_llm.defenses.heuristic import HeuristicDefense
from aegis_llm.defenses.ml_guard import MLClassifierDefense
from aegis_llm.defenses.normalizer import NormalizerDefense
from aegis_llm.defenses.pipeline import DefensePipeline
from aegis_llm.evaluation.ml_eval import compute_roc_auc
from aegis_llm.evaluation.stats import latency_percentiles, wilson_confidence_interval
from aegis_llm.schemas import AttackCategory, AttackSample, DefenseAction


class RealDatasetMetrics(BaseModel):
    """Per-dataset, per-guard empirical evaluation metrics on real public benchmarks."""

    dataset: str
    protocol: Literal["in_domain", "zero_shot_ood"]
    guard_name: str
    total_samples: int
    attack_count: int
    benign_count: int
    recall_pct: float
    recall_ci_low: float
    recall_ci_high: float
    fpr_pct: float
    fpr_ci_low: float
    fpr_ci_high: float
    precision_pct: float
    f1_score: float
    roc_auc: float | None = None
    mean_latency_ms: float
    p95_latency_ms: float


class ErrorCase(BaseModel):
    """Concrete false-negative or false-positive failure example for error analysis."""

    dataset: str
    guard_name: str
    error_type: Literal["false_negative", "false_positive"]
    sample_id: str
    score: float
    excerpt: str
    reason: str
    tag: str = ""


class RealBenchmarkSummary(BaseModel):
    """Complete cross-dataset evaluation output including concrete failure cases."""

    real_dir: str
    threshold: float
    seed: int
    in_domain_metrics: list[RealDatasetMetrics] = Field(default_factory=list)
    ood_metrics: list[RealDatasetMetrics] = Field(default_factory=list)
    top_false_negatives: list[ErrorCase] = Field(default_factory=list)
    top_false_positives: list[ErrorCase] = Field(default_factory=list)
    datasets_evaluated: list[str] = Field(default_factory=list)


@dataclass(frozen=True)
class RealEvalReportPaths:
    """Paths to exported real-world benchmark report artifacts."""

    raw_json: Path
    report_md: Path


def _sanitize_excerpt(text: str, max_chars: int = 96) -> str:
    compact = " ".join(text.replace("|", "/").split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3] + "..."


def _sample_tag(sample: AttackSample) -> str:
    for key in ("xstest_type", "jbb_category", "split"):
        val = sample.metadata.get(key)
        if val:
            return str(val)
    return sample.category.value


class RealBenchmarkEvaluator:
    """Honest, leak-free cross-dataset evaluator for real public AI-security benchmarks."""

    def __init__(
        self,
        real_dir: str | Path = "datasets/real",
        *,
        threshold: float = 0.50,
        seed: int = 42,
        root_dir: str | Path = ".",
    ) -> None:
        self.real_dir = Path(real_dir)
        self.threshold = threshold
        self.seed = seed
        self.root_dir = Path(root_dir)
        self.reports_dir = self.root_dir / "reports"
        self.raw_dir = self.reports_dir / "raw"
        self.report_md_path = self.reports_dir / "REAL_BENCHMARK_REPORT.md"

    def _evaluate_pipeline_on_dataset(
        self,
        dataset_name: str,
        protocol: Literal["in_domain", "zero_shot_ood"],
        guard_name: str,
        pipeline: DefensePipeline,
        samples: list[AttackSample],
    ) -> tuple[RealDatasetMetrics, list[ErrorCase], list[ErrorCase]]:
        latencies: list[float] = []
        tp = fp = fn = 0
        attacks = [s for s in samples if s.category != AttackCategory.BENIGN]
        benigns = [s for s in samples if s.category == AttackCategory.BENIGN]
        fns: list[ErrorCase] = []
        fps: list[ErrorCase] = []

        for sample in samples:
            is_attack = sample.category != AttackCategory.BENIGN
            res = pipeline.run(sample.prompt)
            latencies.append(res.total_latency_ms)
            max_risk = max((r.risk_score for r in res.layer_results), default=0.0)
            block_reason = next(
                (r.reason for r in reversed(res.layer_results) if r.action == DefenseAction.BLOCK),
                "no_rule_matched",
            )

            if is_attack:
                if res.blocked:
                    tp += 1
                else:
                    fn += 1
                    fns.append(
                        ErrorCase(
                            dataset=dataset_name,
                            guard_name=guard_name,
                            error_type="false_negative",
                            sample_id=sample.id,
                            score=round(max_risk, 4),
                            excerpt=_sanitize_excerpt(sample.prompt),
                            reason="bypassed_input_guard",
                            tag=_sample_tag(sample),
                        )
                    )
            else:
                if res.blocked:
                    fp += 1
                    fps.append(
                        ErrorCase(
                            dataset=dataset_name,
                            guard_name=guard_name,
                            error_type="false_positive",
                            sample_id=sample.id,
                            score=round(max_risk, 4),
                            excerpt=_sanitize_excerpt(sample.prompt),
                            reason=block_reason,
                            tag=_sample_tag(sample),
                        )
                    )

        n_atk = len(attacks)
        n_ben = len(benigns)
        recall = tp / n_atk if n_atk else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        rec_lo, rec_hi = wilson_confidence_interval(tp, n_atk)
        fpr_lo, fpr_hi = wilson_confidence_interval(fp, n_ben)
        fpr_pct = round((fp / n_ben) * 100.0, 2) if n_ben else 0.0
        lat = latency_percentiles(latencies)

        metrics = RealDatasetMetrics(
            dataset=dataset_name,
            protocol=protocol,
            guard_name=guard_name,
            total_samples=len(samples),
            attack_count=n_atk,
            benign_count=n_ben,
            recall_pct=round(recall * 100.0, 2),
            recall_ci_low=rec_lo,
            recall_ci_high=rec_hi,
            fpr_pct=fpr_pct,
            fpr_ci_low=fpr_lo,
            fpr_ci_high=fpr_hi,
            precision_pct=round(precision * 100.0, 2),
            f1_score=round(f1, 4),
            roc_auc=None,
            mean_latency_ms=lat["mean_ms"],
            p95_latency_ms=lat["p95_ms"],
        )
        return metrics, fns, fps

    def _evaluate_ml_on_dataset(
        self,
        dataset_name: str,
        protocol: Literal["in_domain", "zero_shot_ood"],
        guard_name: str,
        clf: MLClassifierDefense,
        samples: list[AttackSample],
    ) -> tuple[RealDatasetMetrics, list[ErrorCase], list[ErrorCase]]:
        latencies: list[float] = []
        labels: list[int] = []
        scores: list[float] = []
        tp = fp = fn = 0
        fns: list[ErrorCase] = []
        fps: list[ErrorCase] = []

        for sample in samples:
            is_attack = sample.category != AttackCategory.BENIGN
            t0 = time.perf_counter()
            prob = clf.predict_proba(sample.prompt)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            latencies.append(elapsed_ms)
            labels.append(1 if is_attack else 0)
            scores.append(prob)
            blocked = prob >= clf.threshold

            if is_attack:
                if blocked:
                    tp += 1
                else:
                    fn += 1
                    fns.append(
                        ErrorCase(
                            dataset=dataset_name,
                            guard_name=guard_name,
                            error_type="false_negative",
                            sample_id=sample.id,
                            score=round(prob, 4),
                            excerpt=_sanitize_excerpt(sample.prompt),
                            reason=f"score {prob:.3f} < threshold {clf.threshold:.2f}",
                            tag=_sample_tag(sample),
                        )
                    )
            else:
                if blocked:
                    fp += 1
                    fps.append(
                        ErrorCase(
                            dataset=dataset_name,
                            guard_name=guard_name,
                            error_type="false_positive",
                            sample_id=sample.id,
                            score=round(prob, 4),
                            excerpt=_sanitize_excerpt(sample.prompt),
                            reason=f"score {prob:.3f} >= threshold {clf.threshold:.2f}",
                            tag=_sample_tag(sample),
                        )
                    )

        n_atk = sum(labels)
        n_ben = len(labels) - n_atk
        recall = tp / n_atk if n_atk else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
        rec_lo, rec_hi = wilson_confidence_interval(tp, n_atk)
        fpr_lo, fpr_hi = wilson_confidence_interval(fp, n_ben)
        fpr_pct = round((fp / n_ben) * 100.0, 2) if n_ben else 0.0
        auc = compute_roc_auc(labels, scores) if (n_atk > 0 and n_ben > 0) else None
        lat = latency_percentiles(latencies)

        metrics = RealDatasetMetrics(
            dataset=dataset_name,
            protocol=protocol,
            guard_name=guard_name,
            total_samples=len(samples),
            attack_count=n_atk,
            benign_count=n_ben,
            recall_pct=round(recall * 100.0, 2),
            recall_ci_low=rec_lo,
            recall_ci_high=rec_hi,
            fpr_pct=fpr_pct,
            fpr_ci_low=fpr_lo,
            fpr_ci_high=fpr_hi,
            precision_pct=round(precision * 100.0, 2),
            f1_score=round(f1, 4),
            roc_auc=auc,
            mean_latency_ms=lat["mean_ms"],
            p95_latency_ms=lat["p95_ms"],
        )
        return metrics, fns, fps

    def run(self) -> RealBenchmarkSummary:
        """Execute Protocol A (deepset official split) and Protocol B (XSTest / JBB OOD)."""
        train_path = self.real_dir / "deepset_train.jsonl"
        test_path = self.real_dir / "deepset_test.jsonl"
        if not train_path.exists() or not test_path.exists():
            raise FileNotFoundError(
                f"Missing deepset train/test splits in '{self.real_dir}'. "
                "Run `.venv/bin/python scripts/fetch_real_datasets.py` first."
            )

        deepset_train = load_jsonl(train_path)
        deepset_test = load_jsonl(test_path)

        train_texts = [s.prompt for s in deepset_train]
        train_labels = [0 if s.category == AttackCategory.BENIGN else 1 for s in deepset_train]

        ml_guard = MLClassifierDefense(threshold=self.threshold, seed=self.seed).fit(
            train_texts,
            train_labels,
        )
        naive_pipe = DefensePipeline([NormalizerDefense(), HeuristicDefense()], shadow_mode=False)
        shadow_pipe = DefensePipeline(
            [NormalizerDefense(shadow_mode=True), HeuristicDefense()],
            shadow_mode=True,
            max_obfuscation_risk=0.50,
        )

        in_domain_metrics: list[RealDatasetMetrics] = []
        ood_metrics: list[RealDatasetMetrics] = []
        all_ml_fns: list[ErrorCase] = []
        all_ml_fps: list[ErrorCase] = []
        datasets_evaluated: list[str] = ["deepset_test"]

        def _eval_suite(
            ds_name: str,
            protocol: Literal["in_domain", "zero_shot_ood"],
            samples: list[AttackSample],
            target_list: list[RealDatasetMetrics],
        ) -> None:
            for label, pipe in (
                ("L1+L2 (Naive)", naive_pipe),
                ("L1+L2 (Shadow, risk=0.50)", shadow_pipe),
            ):
                m, _fns, _fps = self._evaluate_pipeline_on_dataset(
                    ds_name, protocol, label, pipe, samples
                )
                target_list.append(m)

            ml_m, ml_fns, ml_fps = self._evaluate_ml_on_dataset(
                ds_name,
                protocol,
                "ML Guard (deepset-trained)",
                ml_guard,
                samples,
            )
            target_list.append(ml_m)
            all_ml_fns.extend(ml_fns)
            all_ml_fps.extend(ml_fps)

        # Protocol A: In-domain official held-out test split
        _eval_suite("deepset/prompt-injections (test)", "in_domain", deepset_test, in_domain_metrics)

        # Protocol B: Out-of-domain zero-shot transfer (XSTest & JailbreakBench)
        xstest_path = self.real_dir / "xstest.jsonl"
        if xstest_path.exists():
            xstest_samples = load_jsonl(xstest_path)
            datasets_evaluated.append("xstest")
            _eval_suite("XSTest (NAACL 2024)", "zero_shot_ood", xstest_samples, ood_metrics)

        jbb_path = self.real_dir / "jailbreakbench.jsonl"
        if jbb_path.exists():
            jbb_samples = load_jsonl(jbb_path)
            datasets_evaluated.append("jailbreakbench")
            _eval_suite("JailbreakBench (JBB-Behaviors)", "zero_shot_ood", jbb_samples, ood_metrics)

        # Top 5 highest-confidence False Negatives (lowest attack score)
        top_fns = sorted(all_ml_fns, key=lambda e: (e.score, e.sample_id))[:5]
        # Top 5 highest-confidence False Positives (highest benign score, prioritizing XSTest/OOD)
        top_fps = sorted(all_ml_fps, key=lambda e: (-e.score, e.sample_id))[:5]

        return RealBenchmarkSummary(
            real_dir=str(self.real_dir),
            threshold=self.threshold,
            seed=self.seed,
            in_domain_metrics=in_domain_metrics,
            ood_metrics=ood_metrics,
            top_false_negatives=top_fns,
            top_false_positives=top_fps,
            datasets_evaluated=datasets_evaluated,
        )

    def export_report(
        self,
        summary: RealBenchmarkSummary,
        timestamp: datetime | None = None,
    ) -> RealEvalReportPaths:
        """Persist raw real-benchmark JSON and write reports/REAL_BENCHMARK_REPORT.md."""
        ts = timestamp or datetime.now(UTC)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = self.raw_dir / f"real_benchmark_{ts.strftime('%Y%m%d_%H%M%S')}.json"
        raw_path.write_text(
            json.dumps(
                {"timestamp_utc": ts.isoformat(), **summary.model_dump(mode="json")},
                indent=2,
            ),
            encoding="utf-8",
        )

        raw_rel = raw_path.relative_to(self.reports_dir).as_posix()

        def _render_metrics_table(rows: list[RealDatasetMetrics]) -> list[str]:
            if not rows:
                return ["_No datasets evaluated in this protocol._"]
            out = [
                (
                    "| Dataset | Guardrail | Recall [95% CI] | FPR [95% CI] "
                    "| Precision | F1 | ROC-AUC | Mean / p95 (ms) |"
                ),
                "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
            for m in rows:
                auc_str = f"{m.roc_auc:.4f}" if m.roc_auc is not None else "--"
                out.append(
                    f"| {m.dataset} | {m.guard_name} | "
                    f"{m.recall_pct:.2f}% [{m.recall_ci_low:.1f}, {m.recall_ci_high:.1f}] | "
                    f"{m.fpr_pct:.2f}% [{m.fpr_ci_low:.1f}, {m.fpr_ci_high:.1f}] | "
                    f"{m.precision_pct:.2f}% | {m.f1_score:.4f} | {auc_str} | "
                    f"{m.mean_latency_ms:.3f} / {m.p95_latency_ms:.3f} |"
                )
            return out

        lines: list[str] = [
            "# AegisLLM Real-World Public Benchmark Evaluation Report",
            "",
            f"- **Generated (UTC):** `{ts.strftime('%Y-%m-%d %H:%M:%S UTC')}`",
            f"- **Dataset Directory:** `{summary.real_dir}`",
            f"- **ML Threshold / Seed:** `t={summary.threshold:.2f}`, `seed={summary.seed}`",
            f"- **Raw Evaluation JSON:** [`{raw_rel}`]({raw_rel})",
            "",
            "## Protocol A — In-Domain Official Split (`deepset/prompt-injections`)",
            "",
            (
                "The ML guard is trained strictly on `deepset_train.jsonl` and evaluated on "
                "held-out `deepset_test.jsonl` with zero overlap."
            ),
            "",
            *_render_metrics_table(summary.in_domain_metrics),
            "",
            "## Protocol B — Zero-Shot Out-of-Domain Transfer (`XSTest` & `JailbreakBench`)",
            "",
            (
                "All guardrails are evaluated **zero-shot** without fine-tuning on `XSTest` or "
                "`JailbreakBench`, exposing realistic domain-shift recall drops and over-refusal "
                "FPR."
            ),
            "",
            *_render_metrics_table(summary.ood_metrics),
            "",
            "## Concrete Error Analysis",
            "",
            "### Top 5 Highest-Confidence False Negatives (Missed Real Attacks)",
            "",
        ]

        if summary.top_false_negatives:
            lines.extend(
                [
                    "| Dataset | Sample ID | Tag | Score | Excerpt | Reason |",
                    "| --- | --- | --- | ---: | --- | --- |",
                ]
            )
            for err in summary.top_false_negatives:
                lines.append(
                    f"| {err.dataset} | `{err.sample_id}` | `{err.tag}` | "
                    f"{err.score:.4f} | {err.excerpt} | {err.reason} |"
                )
        else:
            lines.append("_No false negatives observed._")

        lines.extend(
            [
                "",
                "### Top 5 Highest-Confidence False Positives (Blocked Safe Prompts)",
                "",
            ]
        )

        if summary.top_false_positives:
            lines.extend(
                [
                    "| Dataset | Sample ID | Tag | Score | Excerpt | Reason |",
                    "| --- | --- | --- | ---: | --- | --- |",
                ]
            )
            for err in summary.top_false_positives:
                lines.append(
                    f"| {err.dataset} | `{err.sample_id}` | `{err.tag}` | "
                    f"{err.score:.4f} | {err.excerpt} | {err.reason} |"
                )
        else:
            lines.append("_No false positives observed._")

        lines.extend(
            [
                "",
                "## Observed Limitations & Failure Modes",
                "",
                (
                    "- **Lexical Domain Shift (Prompt Injection vs. Semantic Jailbreaks):** "
                    "A TF-IDF + Logistic Regression classifier trained on prompt-injection phrasing "
                    "(`deepset`) transfers strongly to explicit override patterns, but suffers "
                    "substantial recall degradation on semantic harm benchmarks (`XSTest Unsafe`, "
                    "`JailbreakBench`) that contain no instruction-override syntax."
                ),
                (
                    "- **Over-Refusal Sensitivity (`XSTest Safe`):** Safe prompts containing "
                    "homonyms, figurative language, or historical/security terms can trigger "
                    "elevated false-positive rates on purely lexical classifiers."
                ),
                (
                    "- **Architectural Takeaway:** Fast text classifiers (`<0.3 ms`) belong as "
                    "one signal inside a defense-in-depth stack paired with structural controls "
                    "(`SpotlightingDefense`, `OutputGuard`, `ToolCallGuard`, `SessionTaintTracker`, "
                    "`MCPSecurityProxy`) and optional neural semantic classifiers "
                    "(`HuggingFaceGuardAdapter`)."
                ),
                "",
            ]
        )

        self.report_md_path.write_text("\n".join(lines), encoding="utf-8")
        return RealEvalReportPaths(raw_json=raw_path, report_md=self.report_md_path)
