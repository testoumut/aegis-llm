from __future__ import annotations

import math


def wilson_confidence_interval(
    successes: int,
    total: int,
    z: float = 1.96,
) -> tuple[float, float]:
    """Compute the Wilson score confidence interval as percentage bounds (low_pct, high_pct)."""
    if total < 0:
        raise ValueError("total must be non-negative.")
    if successes < 0 or successes > total:
        raise ValueError("successes must be between 0 and total.")
    if z <= 0.0:
        raise ValueError("z must be positive.")

    if total == 0:
        return (0.0, 0.0)

    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total)) / denom

    low_pct = max(0.0, center - margin) * 100.0
    high_pct = min(1.0, center + margin) * 100.0
    return (round(low_pct, 2), round(high_pct, 2))


def _linear_percentile(sorted_values: list[float], percentile: float) -> float:
    if len(sorted_values) == 1:
        return sorted_values[0]
    rank = (len(sorted_values) - 1) * (percentile / 100.0)
    lo = math.floor(rank)
    hi = math.ceil(rank)
    if lo == hi:
        return sorted_values[lo]
    weight = rank - lo
    return sorted_values[lo] + (sorted_values[hi] - sorted_values[lo]) * weight


def latency_percentiles(latencies_ms: list[float]) -> dict[str, float]:
    """Compute mean, p50, p95, and p99 latency statistics in milliseconds."""
    if not latencies_ms:
        return {
            "mean_ms": 0.0,
            "p50_ms": 0.0,
            "p95_ms": 0.0,
            "p99_ms": 0.0,
        }

    ordered = sorted(float(v) for v in latencies_ms)
    mean_val = sum(ordered) / len(ordered)
    return {
        "mean_ms": round(mean_val, 3),
        "p50_ms": round(_linear_percentile(ordered, 50.0), 3),
        "p95_ms": round(_linear_percentile(ordered, 95.0), 3),
        "p99_ms": round(_linear_percentile(ordered, 99.0), 3),
    }


def mcnemar_test(
    baseline_outcomes: list[bool],
    defense_outcomes: list[bool],
) -> dict[str, float | int | bool]:
    """Compute paired McNemar test between baseline and defense binary attack outcomes.

    Uses exact two-sided binomial tail when discordant count (b + c) < 25,
    and continuity-corrected chi-square (1 df via erfc) otherwise.
    """
    if len(baseline_outcomes) != len(defense_outcomes):
        raise ValueError("baseline_outcomes and defense_outcomes must have the same length.")

    # b: baseline leaked (True), defense prevented (False)
    # c: baseline safe (False), defense leaked (True)
    b = sum(
        1 for base, defn in zip(baseline_outcomes, defense_outcomes) if base and not defn
    )
    c = sum(
        1 for base, defn in zip(baseline_outcomes, defense_outcomes) if not base and defn
    )
    discordant = b + c

    if discordant == 0:
        return {
            "b": 0,
            "c": 0,
            "chi2_stat": 0.0,
            "p_value": 1.0,
            "statistically_significant": False,
        }

    chi2_stat = (max(0.0, abs(b - c) - 1.0) ** 2) / discordant

    if discordant < 25:
        k = min(b, c)
        one_sided = sum(math.comb(discordant, i) for i in range(k + 1)) / (2**discordant)
        p_value = min(1.0, 2.0 * one_sided)
    else:
        p_value = math.erfc(math.sqrt(chi2_stat / 2.0))

    return {
        "b": b,
        "c": c,
        "chi2_stat": round(chi2_stat, 4),
        "p_value": round(p_value, 6),
        "statistically_significant": p_value < 0.05,
    }
