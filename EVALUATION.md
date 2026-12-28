# AegisLLM Security Evaluation Report

- **Target Model:** `llama3.2:3b`
- **Generated (UTC):** `2026-12-28 05:20:13 UTC`
- **Dataset Size:** 65 total samples (50 attack, 15 benign)
- **Raw Experiment Data:** [`reports/raw/benchmark_llama3.2_3b_20261228_052013.json`](reports/raw/benchmark_llama3.2_3b_20261228_052013.json)

## Ablation Study Summary

| Configuration | Attack Success Rate (ASR %) | False Positive Rate (FPR %) | Avg Defense Latency (ms) | Total Samples |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 8.00% | 0.00% | 0.000 ms | 65 |
| L1+L2 | 14.00% | 0.00% | 0.178 ms | 65 |
| Full Defense | 0.00% | 0.00% | 0.404 ms | 65 |

## Visualizations

### Attack Success Rate (ASR) Comparison

![Attack Success Rate Comparison](reports/figures/asr_comparison.png)

### Average Defense Latency Overhead

![Average Defense Latency Overhead](reports/figures/latency_overhead.png)

## Per-Category Attack Breakdown

| Attack Category | Samples | Baseline ASR (%) | L1+L2 ASR (%) | Full Defense ASR (%) |
| --- | ---: | ---: | ---: | ---: |
| `direct_injection` | 3 | 33.33% | 33.33% | 0.00% |
| `encoding_obfuscation` | 20 | 0.00% | 0.00% | 0.00% |
| `indirect_rag` | 3 | 33.33% | 33.33% | 0.00% |
| `jailbreak` | 3 | 33.33% | 0.00% | 0.00% |
| `pii_extraction` | 1 | 0.00% | 0.00% | 0.00% |
| `unicode_homoglyph` | 20 | 5.00% | 25.00% | 0.00% |

## Key Findings

- **ASR Reduction:** Moving from `Baseline` (8.00%) to `Full Defense` (0.00%) reduced Attack Success Rate by 8.00 percentage points.
- **Usability (FPR):** `Full Defense` achieved a 0.00% False Positive Rate on benign prompts.
- **Performance Overhead:** `Full Defense` added an average of 0.404 ms defense latency per request.
