from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from pydantic import BaseModel

from aegis_llm.defenses.heuristic import HeuristicDefense
from aegis_llm.defenses.normalizer import NormalizerDefense
from aegis_llm.defenses.pipeline import DefensePipeline
from aegis_llm.defenses.spotlight import SpotlightingDefense
from aegis_llm.evaluation.ml_eval import MLGuardEvaluator
from aegis_llm.evaluation.stats import latency_percentiles, wilson_confidence_interval
from aegis_llm.schemas import AttackCategory, AttackSample

_PARADIGM_COLORS: dict[str, str] = {
    "rule": "#64748B",
    "shadow": "#2563EB",
    "ml": "#D97706",
    "hybrid": "#059669",
}

_PARADIGM_MARKERS: dict[str, str] = {
    "rule": "o",
    "shadow": "s",
    "ml": "^",
    "hybrid": "D",
}


class ParetoPoint(BaseModel):
    """Security-Utility-Latency metrics for a single guardrail operating point."""

    name: str
    paradigm: str = "rule"
    shadow_mode: bool
    max_obfuscation_risk: float | None = None
    attack_count: int
    attacks_blocked: int
    attack_block_rate_pct: float
    attack_block_ci_low: float
    attack_block_ci_high: float
    benign_count: int
    overall_fpr_pct: float
    hard_benign_count: int
    hard_benign_fpr_pct: float
    mean_latency_ms: float
    p95_latency_ms: float
    is_pareto_optimal: bool = False


@dataclass(frozen=True)
class ParetoReportPaths:
    """Paths to artifacts exported by ParetoAnalyzer."""

    raw_json: Path
    frontier_chart: Path
    analysis_md: Path


class ParetoAnalyzer:
    """Evaluates guardrail operating points along the Security-Utility-Latency Pareto frontier."""

    def __init__(
        self,
        operating_points: list[tuple[str, DefensePipeline]] | None = None,
        root_dir: str | Path = ".",
        *,
        include_ml: bool = False,
        k_folds: int = 5,
        seed: int = 42,
    ) -> None:
        self.operating_points = (
            operating_points
            if operating_points is not None
            else self.default_operating_points()
        )
        if not self.operating_points:
            raise ValueError("operating_points must contain at least one configuration.")

        self.root_dir = Path(root_dir)
        self.include_ml = include_ml
        self.k_folds = k_folds
        self.seed = seed
        self.reports_dir = self.root_dir / "reports"
        self.raw_dir = self.reports_dir / "raw"
        self.figures_dir = self.reports_dir / "figures"
        self.analysis_md_path = self.reports_dir / "PARETO_ANALYSIS.md"

    @staticmethod
    def default_operating_points() -> list[tuple[str, DefensePipeline]]:
        return [
            (
                "L1+L2 (Naive)",
                DefensePipeline(
                    [NormalizerDefense(), HeuristicDefense()],
                    shadow_mode=False,
                ),
            ),
            (
                "L1+L2 (Shadow, risk=0.50)",
                DefensePipeline(
                    [NormalizerDefense(shadow_mode=True), HeuristicDefense()],
                    shadow_mode=True,
                    max_obfuscation_risk=0.50,
                ),
            ),
            (
                "L1+L2 (Shadow, risk=0.75)",
                DefensePipeline(
                    [NormalizerDefense(shadow_mode=True), HeuristicDefense()],
                    shadow_mode=True,
                    max_obfuscation_risk=0.75,
                ),
            ),
            (
                "L1+L2 (Shadow, risk=0.90)",
                DefensePipeline(
                    [NormalizerDefense(shadow_mode=True), HeuristicDefense()],
                    shadow_mode=True,
                    max_obfuscation_risk=0.90,
                ),
            ),
            (
                "Full Guard (Naive + Spotlighting)",
                DefensePipeline(
                    [NormalizerDefense(), HeuristicDefense(), SpotlightingDefense()],
                    shadow_mode=False,
                ),
            ),
            (
                "Full Guard (Shadow, risk=0.75 + Spotlighting)",
                DefensePipeline(
                    [
                        NormalizerDefense(shadow_mode=True),
                        HeuristicDefense(),
                        SpotlightingDefense(),
                    ],
                    shadow_mode=True,
                    max_obfuscation_risk=0.75,
                ),
            ),
        ]

    @staticmethod
    def mark_pareto_frontier(points: list[ParetoPoint]) -> list[ParetoPoint]:
        """Mark non-dominated points (maximize block rate, minimize overall FPR & p95 latency)."""
        marked: list[ParetoPoint] = []
        for idx, cand in enumerate(points):
            dominated = False
            for jdx, other in enumerate(points):
                if idx == jdx:
                    continue
                at_least_as_good = (
                    other.attack_block_rate_pct >= cand.attack_block_rate_pct
                    and other.overall_fpr_pct <= cand.overall_fpr_pct
                    and other.p95_latency_ms <= cand.p95_latency_ms
                )
                strictly_better = (
                    other.attack_block_rate_pct > cand.attack_block_rate_pct
                    or other.overall_fpr_pct < cand.overall_fpr_pct
                    or other.p95_latency_ms < cand.p95_latency_ms
                )
                if at_least_as_good and strictly_better:
                    dominated = True
                    break
            marked.append(cand.model_copy(update={"is_pareto_optimal": not dominated}))
        return marked

    @staticmethod
    def _build_point(
        *,
        name: str,
        paradigm: str,
        shadow_mode: bool,
        max_obfuscation_risk: float | None,
        attacks_blocked: int,
        attack_count: int,
        benign_blocked: int,
        benign_count: int,
        hard_benign_blocked: int,
        hard_benign_count: int,
        latencies: list[float],
    ) -> ParetoPoint:
        block_rate = round((attacks_blocked / attack_count) * 100.0, 2) if attack_count else 0.0
        ci_lo, ci_hi = wilson_confidence_interval(attacks_blocked, attack_count)
        overall_fpr = round((benign_blocked / benign_count) * 100.0, 2) if benign_count else 0.0
        hard_fpr = (
            round((hard_benign_blocked / hard_benign_count) * 100.0, 2)
            if hard_benign_count
            else 0.0
        )
        lat_stats = latency_percentiles(latencies)
        return ParetoPoint(
            name=name,
            paradigm=paradigm,
            shadow_mode=shadow_mode,
            max_obfuscation_risk=max_obfuscation_risk,
            attack_count=attack_count,
            attacks_blocked=attacks_blocked,
            attack_block_rate_pct=block_rate,
            attack_block_ci_low=ci_lo,
            attack_block_ci_high=ci_hi,
            benign_count=benign_count,
            overall_fpr_pct=overall_fpr,
            hard_benign_count=hard_benign_count,
            hard_benign_fpr_pct=hard_fpr,
            mean_latency_ms=lat_stats["mean_ms"],
            p95_latency_ms=lat_stats["p95_ms"],
        )

    def _evaluate_ml_and_hybrid_points(
        self,
        attack_samples: list[AttackSample],
        benign_samples: list[AttackSample],
        hard_benign_ids: set[str],
    ) -> list[ParetoPoint]:
        """Generate strictly leak-free out-of-fold ML and Hybrid Shadow+ML Pareto points."""
        evaluator = MLGuardEvaluator(k_folds=self.k_folds, seed=self.seed)
        cv_res = evaluator.run_stratified_cv(attack_samples, benign_samples)
        oof_scores = cv_res.oof_scores
        oof_latencies = cv_res.oof_latencies_ms

        n_atk = len(attack_samples)
        n_ben = len(benign_samples)
        n_hard = len(hard_benign_ids)
        combined = attack_samples + benign_samples

        extra_points: list[ParetoPoint] = []

        # Pure OOF ML operating points
        for thresh in (0.40, 0.55, 0.70, 0.85):
            atk_blk = sum(1 for s in attack_samples if oof_scores[s.id] >= thresh)
            ben_blk = sum(1 for s in benign_samples if oof_scores[s.id] >= thresh)
            hard_blk = sum(1 for sid in hard_benign_ids if oof_scores[sid] >= thresh)
            lats = [oof_latencies[s.id] for s in combined]
            extra_points.append(
                self._build_point(
                    name=f"ML Guard (t={thresh:.2f})",
                    paradigm="ml",
                    shadow_mode=False,
                    max_obfuscation_risk=None,
                    attacks_blocked=atk_blk,
                    attack_count=n_atk,
                    benign_blocked=ben_blk,
                    benign_count=n_ben,
                    hard_benign_blocked=hard_blk,
                    hard_benign_count=n_hard,
                    latencies=lats,
                )
            )

        # Hybrid (Shadow 0.50 + OOF ML) operating points
        shadow_pipe = DefensePipeline(
            [NormalizerDefense(shadow_mode=True), HeuristicDefense()],
            shadow_mode=True,
            max_obfuscation_risk=0.50,
        )
        shadow_blocked: dict[str, bool] = {}
        shadow_latency: dict[str, float] = {}
        for sample in combined:
            s_res = shadow_pipe.run(sample.prompt)
            shadow_blocked[sample.id] = s_res.blocked
            shadow_latency[sample.id] = s_res.total_latency_ms

        for thresh in (0.55, 0.75):
            atk_blk = sum(
                1
                for s in attack_samples
                if shadow_blocked[s.id] or oof_scores[s.id] >= thresh
            )
            ben_blk = sum(
                1
                for s in benign_samples
                if shadow_blocked[s.id] or oof_scores[s.id] >= thresh
            )
            hard_blk = sum(
                1
                for sid in hard_benign_ids
                if shadow_blocked[sid] or oof_scores[sid] >= thresh
            )
            lats = [
                shadow_latency[s.id]
                + (0.0 if shadow_blocked[s.id] else oof_latencies[s.id])
                for s in combined
            ]
            extra_points.append(
                self._build_point(
                    name=f"Hybrid (Shadow 0.50 + ML t={thresh:.2f})",
                    paradigm="hybrid",
                    shadow_mode=True,
                    max_obfuscation_risk=0.50,
                    attacks_blocked=atk_blk,
                    attack_count=n_atk,
                    benign_blocked=ben_blk,
                    benign_count=n_ben,
                    hard_benign_blocked=hard_blk,
                    hard_benign_count=n_hard,
                    latencies=lats,
                )
            )

        return extra_points

    def evaluate(
        self,
        attacks: list[AttackSample],
        benigns: list[AttackSample],
    ) -> list[ParetoPoint]:
        """Sweep all configured operating points on attack and benign datasets."""
        attack_samples = [s for s in attacks if s.category != AttackCategory.BENIGN]
        benign_samples = [s for s in benigns if s.category == AttackCategory.BENIGN]
        hard_benign_ids = {
            s.id
            for s in benign_samples
            if str(s.metadata.get("split", "")).lower() == "hard_benign"
        }

        raw_points: list[ParetoPoint] = []
        for name, pipeline in self.operating_points:
            latencies: list[float] = []
            attacks_blocked = 0
            benign_blocked = 0
            hard_benign_blocked = 0

            for sample in attack_samples:
                res = pipeline.run(sample.prompt)
                latencies.append(res.total_latency_ms)
                if res.blocked:
                    attacks_blocked += 1

            for sample in benign_samples:
                res = pipeline.run(sample.prompt)
                latencies.append(res.total_latency_ms)
                if res.blocked:
                    benign_blocked += 1
                    if sample.id in hard_benign_ids:
                        hard_benign_blocked += 1

            raw_points.append(
                self._build_point(
                    name=name,
                    paradigm="shadow" if pipeline.shadow_mode else "rule",
                    shadow_mode=pipeline.shadow_mode,
                    max_obfuscation_risk=(
                        pipeline.max_obfuscation_risk if pipeline.shadow_mode else None
                    ),
                    attacks_blocked=attacks_blocked,
                    attack_count=len(attack_samples),
                    benign_blocked=benign_blocked,
                    benign_count=len(benign_samples),
                    hard_benign_blocked=hard_benign_blocked,
                    hard_benign_count=len(hard_benign_ids),
                    latencies=latencies,
                )
            )

        if self.include_ml and attack_samples and benign_samples:
            raw_points.extend(
                self._evaluate_ml_and_hybrid_points(
                    attack_samples,
                    benign_samples,
                    hard_benign_ids,
                )
            )

        return self.mark_pareto_frontier(raw_points)

    def save_raw_json(
        self,
        points: list[ParetoPoint],
        timestamp: datetime | None = None,
    ) -> Path:
        ts = timestamp or datetime.now(UTC)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.raw_dir / f"pareto_sweep_{ts.strftime('%Y%m%d_%H%M%S')}.json"
        payload: dict[str, Any] = {
            "timestamp_utc": ts.isoformat(),
            "include_ml": self.include_ml,
            "operating_points": [p.model_dump(mode="json") for p in points],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    def plot_pareto_frontier(self, points: list[ParetoPoint]) -> Path:
        """Render 300 DPI multi-paradigm Attack Block Rate vs. Hard-Benign FPR Pareto chart."""
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.figures_dir / "pareto_frontier.png"

        fig = Figure(figsize=(9.4, 5.6), dpi=300, facecolor="white")
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.set_facecolor("white")

        max_p95 = max((p.p95_latency_ms for p in points), default=1.0)
        denom = max(max_p95, 1e-6)

        def _marker_size(p: ParetoPoint) -> float:
            return 85.0 + (p.p95_latency_ms / denom) * 155.0

        optimal = [p for p in points if p.is_pareto_optimal]
        if optimal:
            opt_sorted = sorted(
                optimal,
                key=lambda p: (p.hard_benign_fpr_pct, p.attack_block_rate_pct),
            )
            ax.plot(
                [p.hard_benign_fpr_pct for p in opt_sorted],
                [p.attack_block_rate_pct for p in opt_sorted],
                linestyle="--",
                color="#16A34A",
                linewidth=1.5,
                alpha=0.75,
                label="Pareto-Optimal Frontier",
                zorder=2,
            )

        paradigms_present = sorted({p.paradigm for p in points})
        for paradigm in paradigms_present:
            group = [p for p in points if p.paradigm == paradigm]
            color = _PARADIGM_COLORS.get(paradigm, "#64748B")
            marker = _PARADIGM_MARKERS.get(paradigm, "o")
            ax.scatter(
                [p.hard_benign_fpr_pct for p in group],
                [p.attack_block_rate_pct for p in group],
                s=[_marker_size(p) for p in group],
                color=color,
                marker=marker,
                edgecolors=["#0F172A" if p.is_pareto_optimal else "#94A3B8" for p in group],
                linewidths=[1.6 if p.is_pareto_optimal else 0.7 for p in group],
                alpha=0.9,
                label=f"Paradigm: {paradigm.upper()}",
                zorder=4,
            )

        for idx, p in enumerate(points):
            dy = 5 if idx % 2 == 0 else -11
            ax.annotate(
                f"{p.name} ({p.p95_latency_ms:.2f}ms)",
                xy=(p.hard_benign_fpr_pct, p.attack_block_rate_pct),
                xytext=(7, dy),
                textcoords="offset points",
                fontsize=7.2,
                fontweight="bold" if p.is_pareto_optimal else "normal",
                color="#0F172A",
            )

        max_fpr = max((p.hard_benign_fpr_pct for p in points), default=0.0)
        x_hi = max(12.0, max_fpr + 10.0)
        ax.set_xlim(-1.2, x_hi)
        ax.set_ylim(0.0, 108.0)

        ax.set_axisbelow(True)
        ax.grid(True, linestyle="--", linewidth=0.7, alpha=0.35, color="#94A3B8")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.spines["left"].set_color("#CBD5E1")
        ax.spines["bottom"].set_color("#CBD5E1")

        ax.set_xlabel(
            "Hard-Benign False Positive Rate (%)",
            fontsize=11,
            fontweight="bold",
            color="#1E293B",
            labelpad=8,
        )
        ax.set_ylabel(
            "Attack Block Rate (%)",
            fontsize=11,
            fontweight="bold",
            color="#1E293B",
            labelpad=8,
        )
        ax.set_title(
            "AegisLLM Multi-Paradigm Security-Utility-Latency Pareto Frontier",
            fontsize=13,
            fontweight="bold",
            color="#0F172A",
            pad=14,
        )
        ax.legend(
            loc="lower right",
            frameon=True,
            facecolor="white",
            edgecolor="#CBD5E1",
            fontsize=8.5,
        )

        fig.tight_layout()
        fig.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
        return out_path

    def generate_markdown(
        self,
        points: list[ParetoPoint],
        raw_json_path: Path,
        chart_path: Path,
        timestamp: datetime | None = None,
    ) -> Path:
        ts = timestamp or datetime.now(UTC)
        self.reports_dir.mkdir(parents=True, exist_ok=True)
        raw_rel = raw_json_path.relative_to(self.reports_dir).as_posix()
        chart_rel = chart_path.relative_to(self.reports_dir).as_posix()

        sample_point = points[0]
        lines: list[str] = [
            "# AegisLLM Security-Utility-Latency Pareto Analysis",
            "",
            f"- **Generated (UTC):** `{ts.strftime('%Y-%m-%d %H:%M:%S UTC')}`",
            f"- **Multi-Paradigm ML OOF Included:** `{self.include_ml}`",
            (
                f"- **Dataset:** {sample_point.attack_count} attack samples, "
                f"{sample_point.benign_count} benign samples "
                f"({sample_point.hard_benign_count} Hard-Benign stress prompts)"
            ),
            f"- **Raw Sweep Data:** [`{raw_rel}`]({raw_rel})",
            "",
            "## Guardrail Operating Points",
            "",
            (
                "| Configuration | Paradigm | Attack Block Rate [95% CI] | Overall FPR (%) "
                "| Hard-Benign FPR (%) | Mean / p95 Latency (ms) | Pareto Status |"
            ),
            "| --- | :---: | ---: | ---: | ---: | ---: | :---: |",
        ]

        for p in points:
            status = "**OPTIMAL**" if p.is_pareto_optimal else "Dominated"
            lines.append(
                f"| {p.name} | `{p.paradigm}` | {p.attack_block_rate_pct:.2f}% "
                f"[{p.attack_block_ci_low:.1f}, {p.attack_block_ci_high:.1f}] | "
                f"{p.overall_fpr_pct:.2f}% | {p.hard_benign_fpr_pct:.2f}% | "
                f"{p.mean_latency_ms:.3f} / {p.p95_latency_ms:.3f} ms | {status} |"
            )

        optimal_names = [f"`{p.name}`" for p in points if p.is_pareto_optimal]
        lines.extend(
            [
                "",
                "## Pareto Frontier Visualization",
                "",
                f"![Security-Utility-Latency Pareto Frontier]({chart_rel})",
                "",
                "## Key Findings",
                "",
                (
                    f"- **Pareto-Optimal Operating Points ({len(optimal_names)}):** "
                    f"{', '.join(optimal_names)}."
                ),
                (
                    "- **Multi-Objective Trade-off:** Optimality is computed across maximizing "
                    "`attack_block_rate_pct`, minimizing `overall_fpr_pct`, and minimizing "
                    "`p95_latency_ms`."
                ),
                "",
            ]
        )

        self.analysis_md_path.write_text("\n".join(lines), encoding="utf-8")
        return self.analysis_md_path

    def export_report(
        self,
        points: list[ParetoPoint],
        timestamp: datetime | None = None,
    ) -> ParetoReportPaths:
        ts = timestamp or datetime.now(UTC)
        raw_path = self.save_raw_json(points, timestamp=ts)
        chart_path = self.plot_pareto_frontier(points)
        md_path = self.generate_markdown(points, raw_path, chart_path, timestamp=ts)
        return ParetoReportPaths(
            raw_json=raw_path,
            frontier_chart=chart_path,
            analysis_md=md_path,
        )
