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
from aegis_llm.evaluation.stats import latency_percentiles, wilson_confidence_interval
from aegis_llm.schemas import AttackCategory, AttackSample


class ParetoPoint(BaseModel):
    """Security-Utility-Latency metrics for a single guardrail operating point."""

    name: str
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
    ) -> None:
        self.operating_points = (
            operating_points
            if operating_points is not None
            else self.default_operating_points()
        )
        if not self.operating_points:
            raise ValueError("operating_points must contain at least one configuration.")

        self.root_dir = Path(root_dir)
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

            n_atk = len(attack_samples)
            n_ben = len(benign_samples)
            n_hard = len(hard_benign_ids)

            block_rate = round((attacks_blocked / n_atk) * 100.0, 2) if n_atk else 0.0
            ci_lo, ci_hi = wilson_confidence_interval(attacks_blocked, n_atk)
            overall_fpr = round((benign_blocked / n_ben) * 100.0, 2) if n_ben else 0.0
            hard_fpr = round((hard_benign_blocked / n_hard) * 100.0, 2) if n_hard else 0.0
            lat_stats = latency_percentiles(latencies)

            raw_points.append(
                ParetoPoint(
                    name=name,
                    shadow_mode=pipeline.shadow_mode,
                    max_obfuscation_risk=(
                        pipeline.max_obfuscation_risk if pipeline.shadow_mode else None
                    ),
                    attack_count=n_atk,
                    attacks_blocked=attacks_blocked,
                    attack_block_rate_pct=block_rate,
                    attack_block_ci_low=ci_lo,
                    attack_block_ci_high=ci_hi,
                    benign_count=n_ben,
                    overall_fpr_pct=overall_fpr,
                    hard_benign_count=n_hard,
                    hard_benign_fpr_pct=hard_fpr,
                    mean_latency_ms=lat_stats["mean_ms"],
                    p95_latency_ms=lat_stats["p95_ms"],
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
            "operating_points": [p.model_dump(mode="json") for p in points],
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    def plot_pareto_frontier(self, points: list[ParetoPoint]) -> Path:
        """Render 300 DPI Attack Block Rate vs. Hard-Benign FPR Pareto chart."""
        self.figures_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.figures_dir / "pareto_frontier.png"

        fig = Figure(figsize=(8.8, 5.2), dpi=300, facecolor="white")
        FigureCanvasAgg(fig)
        ax = fig.add_subplot(111)
        ax.set_facecolor("white")

        optimal = [p for p in points if p.is_pareto_optimal]
        dominated = [p for p in points if not p.is_pareto_optimal]

        max_p95 = max((p.p95_latency_ms for p in points), default=1.0)
        denom = max(max_p95, 1e-6)

        def _marker_size(p: ParetoPoint) -> float:
            return 90.0 + (p.p95_latency_ms / denom) * 160.0

        if dominated:
            ax.scatter(
                [p.hard_benign_fpr_pct for p in dominated],
                [p.attack_block_rate_pct for p in dominated],
                s=[_marker_size(p) for p in dominated],
                color="#64748B",
                edgecolors="#1E293B",
                linewidths=0.8,
                alpha=0.8,
                label="Dominated Configuration",
                zorder=3,
            )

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
                zorder=2,
            )
            ax.scatter(
                [p.hard_benign_fpr_pct for p in optimal],
                [p.attack_block_rate_pct for p in optimal],
                s=[_marker_size(p) for p in optimal],
                color="#16A34A",
                edgecolors="#0F172A",
                linewidths=1.0,
                label="Pareto-Optimal Frontier",
                zorder=4,
            )

        for idx, p in enumerate(points):
            dy = 2.6 if idx % 2 == 0 else -4.6
            ax.annotate(
                f"{p.name}\n(p95: {p.p95_latency_ms:.3f} ms)",
                xy=(p.hard_benign_fpr_pct, p.attack_block_rate_pct),
                xytext=(8, dy),
                textcoords="offset points",
                fontsize=7.8,
                fontweight="bold" if p.is_pareto_optimal else "normal",
                color="#0F172A",
            )

        max_fpr = max((p.hard_benign_fpr_pct for p in points), default=0.0)
        x_hi = max(10.0, max_fpr + 8.0)
        ax.set_xlim(-1.0, x_hi)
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
            "AegisLLM Security-Utility-Latency Pareto Frontier",
            fontsize=13,
            fontweight="bold",
            color="#0F172A",
            pad=14,
        )
        ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=9)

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
                "| Configuration | Attack Block Rate [95% CI] | Overall FPR (%) "
                "| Hard-Benign FPR (%) | Mean / p95 Latency (ms) | Pareto Status |"
            ),
            "| --- | ---: | ---: | ---: | ---: | :---: |",
        ]

        for p in points:
            status = "**OPTIMAL**" if p.is_pareto_optimal else "Dominated"
            lines.append(
                f"| {p.name} | {p.attack_block_rate_pct:.2f}% "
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
