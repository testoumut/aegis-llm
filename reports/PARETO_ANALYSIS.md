# AegisLLM Security-Utility-Latency Pareto Analysis

- **Generated (UTC):** `2026-12-30 23:43:54 UTC`
- **Dataset:** 150 attack samples, 60 benign samples (30 Hard-Benign stress prompts)
- **Raw Sweep Data:** [`raw/pareto_sweep_20261230_234354.json`](raw/pareto_sweep_20261230_234354.json)

## Guardrail Operating Points

| Configuration | Attack Block Rate [95% CI] | Overall FPR (%) | Hard-Benign FPR (%) | Mean / p95 Latency (ms) | Pareto Status |
| --- | ---: | ---: | ---: | ---: | :---: |
| L1+L2 (Naive) | 14.67% [9.9, 21.2] | 0.00% | 0.00% | 0.019 / 0.031 ms | Dominated |
| L1+L2 (Shadow, risk=0.50) | 21.33% [15.5, 28.6] | 0.00% | 0.00% | 0.017 / 0.030 ms | **OPTIMAL** |
| L1+L2 (Shadow, risk=0.75) | 17.33% [12.1, 24.2] | 0.00% | 0.00% | 0.018 / 0.031 ms | Dominated |
| L1+L2 (Shadow, risk=0.90) | 17.33% [12.1, 24.2] | 0.00% | 0.00% | 0.018 / 0.031 ms | Dominated |
| Full Guard (Naive + Spotlighting) | 14.67% [9.9, 21.2] | 0.00% | 0.00% | 0.017 / 0.030 ms | Dominated |
| Full Guard (Shadow, risk=0.75 + Spotlighting) | 17.33% [12.1, 24.2] | 0.00% | 0.00% | 0.018 / 0.031 ms | Dominated |

## Pareto Frontier Visualization

![Security-Utility-Latency Pareto Frontier](figures/pareto_frontier.png)

## Key Findings

- **Pareto-Optimal Operating Points (1):** `L1+L2 (Shadow, risk=0.50)`.
- **Multi-Objective Trade-off:** Optimality is computed across maximizing `attack_block_rate_pct`, minimizing `overall_fpr_pct`, and minimizing `p95_latency_ms`.
