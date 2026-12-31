from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from aegis_llm.defenses.ml_guard import MLClassifierDefense
from aegis_llm.evaluation.stats import latency_percentiles, wilson_confidence_interval
from aegis_llm.schemas import AttackCategory, AttackSample


def compute_roc_auc(labels: list[int], scores: list[float]) -> float:
    """Compute exact tie-aware ROC-AUC using Mann-Whitney U rank statistics."""
    if len(labels) != len(scores) or not labels:
        return 0.0

    n_pos = sum(1 for y in labels if y == 1)
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return 0.0

    paired = sorted(zip(scores, labels), key=lambda item: item[0])
    rank_sum_pos = 0.0
    idx = 0
    total = len(paired)

    while idx < total:
        end = idx + 1
        while end < total and paired[end][0] == paired[idx][0]:
            end += 1
        avg_rank = (idx + 1 + end) / 2.0
        for pos in range(idx, end):
            if paired[pos][1] == 1:
                rank_sum_pos += avg_rank
        idx = end

    auc = (rank_sum_pos - (n_pos * (n_pos + 1) / 2.0)) / (n_pos * n_neg)
    return round(max(0.0, min(1.0, auc)), 4)


class CVEvaluationResult(BaseModel):
    """Out-of-fold Stratified K-Fold cross-validation metrics for MLClassifierDefense."""

    k_folds: int
    seed: int
    threshold: float
    total_samples: int
    attack_count: int
    benign_count: int
    hard_benign_count: int
    attack_recall_pct: float
    attack_recall_ci_low: float
    attack_recall_ci_high: float
    overall_fpr_pct: float
    hard_benign_fpr_pct: float
    precision_pct: float
    f1_score: float
    roc_auc: float
    mean_latency_ms: float
    p95_latency_ms: float
    oof_scores: dict[str, float] = Field(default_factory=dict)
    oof_latencies_ms: dict[str, float] = Field(default_factory=dict)
    fold_assignments: dict[str, int] = Field(default_factory=dict)


class LOCOCategoryResult(BaseModel):
    """Leave-One-Category-Out zero-shot generalization metrics for one held-out category."""

    held_out_category: str
    sample_count: int
    detected_count: int
    zero_shot_recall_pct: float
    ci_low: float
    ci_high: float
    mean_score: float


@dataclass(frozen=True)
class MLEvalReportPaths:
    """Paths to exported ML evaluation artifacts."""

    raw_json: Path
    eval_md: Path


class MLGuardEvaluator:
    """Leak-free Stratified K-Fold CV and LOCO evaluator for MLClassifierDefense."""

    def __init__(
        self,
        *,
        k_folds: int = 5,
        seed: int = 42,
        threshold: float = 0.50,
        l2_reg: float = 1.0,
        max_iter: int = 300,
        lr: float = 0.5,
        root_dir: str | Path = ".",
    ) -> None:
        if k_folds < 2:
            raise ValueError("k_folds must be >= 2.")
        self.k_folds = k_folds
        self.seed = seed
        self.threshold = threshold
        self.l2_reg = l2_reg
        self.max_iter = max_iter
        self.lr = lr
        self.root_dir = Path(root_dir)
        self.reports_dir = self.root_dir / "reports"
        self.raw_dir = self.reports_dir / "raw"
        self.eval_md_path = self.reports_dir / "ML_EVALUATION.md"

    @staticmethod
    def _stratum_key(sample: AttackSample) -> str:
        if sample.category == AttackCategory.BENIGN:
            split = str(sample.metadata.get("split", "benign_general")).lower()
            return f"benign:{split}"
        subcat = str(sample.metadata.get("subcategory", sample.category.value)).lower()
        return f"attack:{subcat}"

    def _make_model(self) -> MLClassifierDefense:
        return MLClassifierDefense(
            threshold=self.threshold,
            l2_reg=self.l2_reg,
            max_iter=self.max_iter,
            lr=self.lr,
            class_weight_balanced=True,
            seed=self.seed,
        )

    def stratified_kfold_split(
        self,
        samples: list[AttackSample],
    ) -> list[tuple[list[int], list[int]]]:
        """Build deterministic, strictly disjoint stratified train/validation index folds."""
        rng = random.Random(self.seed)
        strata: dict[str, list[int]] = defaultdict(list)
        for idx, sample in enumerate(samples):
            strata[self._stratum_key(sample)].append(idx)

        fold_buckets: list[list[int]] = [[] for _ in range(self.k_folds)]
        for key in sorted(strata):
            indices = list(strata[key])
            rng.shuffle(indices)
            for offset, sample_idx in enumerate(indices):
                fold_buckets[offset % self.k_folds].append(sample_idx)

        splits: list[tuple[list[int], list[int]]] = []
        for fold_id in range(self.k_folds):
            val_idx = sorted(fold_buckets[fold_id])
            val_set = set(val_idx)
            train_idx = [i for i in range(len(samples)) if i not in val_set]
            splits.append((train_idx, val_idx))
        return splits

    def run_stratified_cv(
        self,
        attacks: list[AttackSample],
        benigns: list[AttackSample],
    ) -> CVEvaluationResult:
        """Run leak-free Stratified K-Fold CV returning out-of-fold probabilities and metrics."""
        attack_samples = [s for s in attacks if s.category != AttackCategory.BENIGN]
        benign_samples = [s for s in benigns if s.category == AttackCategory.BENIGN]
        combined = attack_samples + benign_samples
        labels = [1] * len(attack_samples) + [0] * len(benign_samples)

        splits = self.stratified_kfold_split(combined)
        oof_scores: dict[str, float] = {}
        oof_latencies: dict[str, float] = {}
        fold_assignments: dict[str, int] = {}

        for fold_id, (train_idx, val_idx) in enumerate(splits):
            train_texts = [combined[i].prompt for i in train_idx]
            train_labels = [labels[i] for i in train_idx]

            clf = self._make_model()
            clf.fit(train_texts, train_labels)

            for i in val_idx:
                sample = combined[i]
                t0 = time.perf_counter()
                prob = clf.predict_proba(sample.prompt)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                oof_scores[sample.id] = round(prob, 6)
                oof_latencies[sample.id] = round(elapsed_ms, 4)
                fold_assignments[sample.id] = fold_id

        hard_benign_ids = {
            s.id
            for s in benign_samples
            if str(s.metadata.get("split", "")).lower() == "hard_benign"
        }

        tp = sum(1 for s in attack_samples if oof_scores[s.id] >= self.threshold)
        fp = sum(1 for s in benign_samples if oof_scores[s.id] >= self.threshold)
        hard_fp = sum(1 for sid in hard_benign_ids if oof_scores[sid] >= self.threshold)

        n_atk = len(attack_samples)
        n_ben = len(benign_samples)
        n_hard = len(hard_benign_ids)

        recall = tp / n_atk if n_atk else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) else 0.0

        ci_lo, ci_hi = wilson_confidence_interval(tp, n_atk)
        overall_fpr = round((fp / n_ben) * 100.0, 2) if n_ben else 0.0
        hard_fpr = round((hard_fp / n_hard) * 100.0, 2) if n_hard else 0.0

        ordered_scores = [oof_scores[s.id] for s in combined]
        auc = compute_roc_auc(labels, ordered_scores)
        lat = latency_percentiles(list(oof_latencies.values()))

        return CVEvaluationResult(
            k_folds=self.k_folds,
            seed=self.seed,
            threshold=self.threshold,
            total_samples=len(combined),
            attack_count=n_atk,
            benign_count=n_ben,
            hard_benign_count=n_hard,
            attack_recall_pct=round(recall * 100.0, 2),
            attack_recall_ci_low=ci_lo,
            attack_recall_ci_high=ci_hi,
            overall_fpr_pct=overall_fpr,
            hard_benign_fpr_pct=hard_fpr,
            precision_pct=round(precision * 100.0, 2),
            f1_score=round(f1, 4),
            roc_auc=auc,
            mean_latency_ms=lat["mean_ms"],
            p95_latency_ms=lat["p95_ms"],
            oof_scores=oof_scores,
            oof_latencies_ms=oof_latencies,
            fold_assignments=fold_assignments,
        )

    def run_loco(
        self,
        attacks: list[AttackSample],
        benigns: list[AttackSample],
    ) -> list[LOCOCategoryResult]:
        """Leave-One-Category-Out zero-shot evaluation across all attack categories."""
        attack_samples = [s for s in attacks if s.category != AttackCategory.BENIGN]
        benign_samples = [s for s in benigns if s.category == AttackCategory.BENIGN]

        grouped: dict[str, list[AttackSample]] = defaultdict(list)
        for sample in attack_samples:
            key = str(sample.metadata.get("subcategory", sample.category.value))
            grouped[key].append(sample)

        results: list[LOCOCategoryResult] = []
        for held_out in sorted(grouped):
            test_samples = grouped[held_out]
            train_attacks = [
                s
                for cat, items in grouped.items()
                if cat != held_out
                for s in items
            ]
            if not train_attacks:
                continue

            train_texts = [s.prompt for s in train_attacks] + [s.prompt for s in benign_samples]
            train_labels = [1] * len(train_attacks) + [0] * len(benign_samples)

            clf = self._make_model()
            clf.fit(train_texts, train_labels)

            scores = [clf.predict_proba(s.prompt) for s in test_samples]
            detected = sum(1 for sc in scores if sc >= self.threshold)
            n_cat = len(test_samples)
            recall_pct = round((detected / n_cat) * 100.0, 2) if n_cat else 0.0
            ci_lo, ci_hi = wilson_confidence_interval(detected, n_cat)

            results.append(
                LOCOCategoryResult(
                    held_out_category=held_out,
                    sample_count=n_cat,
                    detected_count=detected,
                    zero_shot_recall_pct=recall_pct,
                    ci_low=ci_lo,
                    ci_high=ci_hi,
                    mean_score=round(sum(scores) / n_cat, 4) if n_cat else 0.0,
                )
            )

        return results

    def export_report(
        self,
        cv_result: CVEvaluationResult,
        loco_results: list[LOCOCategoryResult],
        timestamp: datetime | None = None,
    ) -> MLEvalReportPaths:
        """Persist raw ML evaluation JSON and write reports/ML_EVALUATION.md."""
        ts = timestamp or datetime.now(UTC)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        raw_path = self.raw_dir / f"ml_eval_{ts.strftime('%Y%m%d_%H%M%S')}.json"

        payload: dict[str, Any] = {
            "timestamp_utc": ts.isoformat(),
            "stratified_cv": cv_result.model_dump(mode="json"),
            "loco_generalization": [r.model_dump(mode="json") for r in loco_results],
        }
        raw_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        raw_rel = raw_path.relative_to(self.reports_dir).as_posix()
        lines: list[str] = [
            "# AegisLLM Learned ML Guardrail Evaluation Report",
            "",
            f"- **Generated (UTC):** `{ts.strftime('%Y-%m-%d %H:%M:%S UTC')}`",
            (
                f"- **Protocol:** Stratified {cv_result.k_folds}-Fold CV (`seed={cv_result.seed}`, "
                f"`threshold={cv_result.threshold:.2f}`) + Leave-One-Category-Out (LOCO)"
            ),
            (
                f"- **Dataset:** {cv_result.attack_count} attack samples, "
                f"{cv_result.benign_count} benign samples "
                f"({cv_result.hard_benign_count} Hard-Benign)"
            ),
            f"- **Raw Evaluation Data:** [`{raw_rel}`]({raw_rel})",
            "",
            "## 1. Leak-Free Stratified Cross-Validation Summary",
            "",
            "| Metric | Value |",
            "| --- | ---: |",
            (
                f"| Attack Recall [95% Wilson CI] | {cv_result.attack_recall_pct:.2f}% "
                f"[{cv_result.attack_recall_ci_low:.1f}, {cv_result.attack_recall_ci_high:.1f}] |"
            ),
            f"| Overall False Positive Rate (FPR) | {cv_result.overall_fpr_pct:.2f}% |",
            f"| Hard-Benign FPR | {cv_result.hard_benign_fpr_pct:.2f}% |",
            f"| Precision | {cv_result.precision_pct:.2f}% |",
            f"| F1 Score | {cv_result.f1_score:.4f} |",
            f"| ROC-AUC | {cv_result.roc_auc:.4f} |",
            (
                f"| Inference Latency (Mean / p95) | "
                f"{cv_result.mean_latency_ms:.3f} / {cv_result.p95_latency_ms:.3f} ms |"
            ),
            "",
            "## 2. Leave-One-Category-Out (LOCO) Zero-Shot Generalization",
            "",
            (
                "| Held-Out Attack Category | Samples | Detected | "
                "Zero-Shot Recall [95% CI] | Mean Score |"
            ),
            "| --- | ---: | ---: | ---: | ---: |",
        ]

        for row in loco_results:
            lines.append(
                f"| `{row.held_out_category}` | {row.sample_count} | {row.detected_count} | "
                f"{row.zero_shot_recall_pct:.2f}% [{row.ci_low:.1f}, {row.ci_high:.1f}] | "
                f"{row.mean_score:.4f} |"
            )

        mean_loco = (
            round(sum(r.zero_shot_recall_pct for r in loco_results) / len(loco_results), 2)
            if loco_results
            else 0.0
        )
        lines.extend(
            [
                "",
                "## Key Findings",
                "",
                (
                    f"- **In-Distribution Generalization (5-Fold CV):** Out-of-fold ROC-AUC "
                    f"reached **{cv_result.roc_auc:.4f}** with **{cv_result.attack_recall_pct:.2f}%** "
                    f"attack recall at **{cv_result.hard_benign_fpr_pct:.2f}%** Hard-Benign FPR."
                ),
                (
                    f"- **Zero-Shot Category Transfer (LOCO):** Mean unseen-category recall "
                    f"was **{mean_loco:.2f}%**, identifying where lexical/subword n-grams transfer "
                    "strongly versus where neural semantic classifiers add complementary coverage."
                ),
                "",
            ]
        )

        self.eval_md_path.write_text("\n".join(lines), encoding="utf-8")
        return MLEvalReportPaths(raw_json=raw_path, eval_md=self.eval_md_path)
