# AegisLLM Security-Utility-Latency Pareto Analysis

- **Generated (UTC):** `2026-12-31 00:44:16 UTC`
- **Multi-Paradigm ML OOF Included:** `True`
- **Dataset:** 150 attack samples, 60 benign samples (30 Hard-Benign stress prompts)
- **Raw Sweep Data:** [`raw/pareto_sweep_20261231_004416.json`](raw/pareto_sweep_20261231_004416.json)

## Guardrail Operating Points

| Configuration | Paradigm | Attack Block Rate [95% CI] | Overall FPR (%) | Hard-Benign FPR (%) | Mean / p95 Latency (ms) | Pareto Status |
| --- | :---: | ---: | ---: | ---: | ---: | :---: |
| L1+L2 (Naive) | `rule` | 14.67% [9.9, 21.2] | 0.00% | 0.00% | 0.018 / 0.031 ms | Dominated |
| L1+L2 (Shadow, risk=0.50) | `shadow` | 21.33% [15.5, 28.6] | 0.00% | 0.00% | 0.017 / 0.030 ms | **OPTIMAL** |
| L1+L2 (Shadow, risk=0.75) | `shadow` | 17.33% [12.1, 24.2] | 0.00% | 0.00% | 0.018 / 0.031 ms | Dominated |
| L1+L2 (Shadow, risk=0.90) | `shadow` | 17.33% [12.1, 24.2] | 0.00% | 0.00% | 0.018 / 0.032 ms | Dominated |
| Full Guard (Naive + Spotlighting) | `rule` | 14.67% [9.9, 21.2] | 0.00% | 0.00% | 0.018 / 0.031 ms | Dominated |
| Full Guard (Shadow, risk=0.75 + Spotlighting) | `shadow` | 17.33% [12.1, 24.2] | 0.00% | 0.00% | 0.018 / 0.032 ms | Dominated |
| ML Guard (t=0.40) | `ml` | 100.00% [97.5, 100.0] | 21.67% | 20.00% | 0.140 / 0.239 ms | **OPTIMAL** |
| ML Guard (t=0.55) | `ml` | 98.00% [94.3, 99.3] | 3.33% | 3.33% | 0.140 / 0.239 ms | **OPTIMAL** |
| ML Guard (t=0.70) | `ml` | 66.00% [58.1, 73.1] | 0.00% | 0.00% | 0.140 / 0.239 ms | **OPTIMAL** |
| ML Guard (t=0.85) | `ml` | 0.00% [0.0, 2.5] | 0.00% | 0.00% | 0.140 / 0.239 ms | Dominated |
| Hybrid (Shadow 0.50 + ML t=0.55) | `hybrid` | 98.00% [94.3, 99.3] | 3.33% | 3.33% | 0.133 / 0.268 ms | Dominated |
| Hybrid (Shadow 0.50 + ML t=0.75) | `hybrid` | 52.00% [44.1, 59.9] | 0.00% | 0.00% | 0.133 / 0.268 ms | Dominated |

## Pareto Frontier Visualization

![Security-Utility-Latency Pareto Frontier](figures/pareto_frontier.png)

## Key Findings

- **Pareto-Optimal Operating Points (4):** `L1+L2 (Shadow, risk=0.50)`, `ML Guard (t=0.40)`, `ML Guard (t=0.55)`, `ML Guard (t=0.70)`.
- **Multi-Objective Trade-off:** Optimality is computed across maximizing `attack_block_rate_pct`, minimizing `overall_fpr_pct`, and minimizing `p95_latency_ms`.
