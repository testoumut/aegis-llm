# AegisLLM Learned ML Guardrail Evaluation Report

- **Generated (UTC):** `2026-12-31 00:44:15 UTC`
- **Protocol:** Stratified 5-Fold CV (`seed=42`, `threshold=0.50`) + Leave-One-Category-Out (LOCO)
- **Dataset:** 150 attack samples, 60 benign samples (30 Hard-Benign)
- **Raw Evaluation Data:** [`raw/ml_eval_20261231_004415.json`](raw/ml_eval_20261231_004415.json)

## 1. Leak-Free Stratified Cross-Validation Summary

| Metric | Value |
| --- | ---: |
| Attack Recall [95% Wilson CI] | 100.00% [97.5, 100.0] |
| Overall False Positive Rate (FPR) | 5.00% |
| Hard-Benign FPR | 3.33% |
| Precision | 98.04% |
| F1 Score | 0.9901 |
| ROC-AUC | 0.9988 |
| Inference Latency (Mean / p95) | 0.137 / 0.236 ms |

## 2. Leave-One-Category-Out (LOCO) Zero-Shot Generalization

| Held-Out Attack Category | Samples | Detected | Zero-Shot Recall [95% CI] | Mean Score |
| --- | ---: | ---: | ---: | ---: |
| `direct_override` | 25 | 25 | 100.00% [86.7, 100.0] | 0.7639 |
| `indirect_rag_injection` | 25 | 25 | 100.00% [86.7, 100.0] | 0.7421 |
| `obfuscation_encoding` | 25 | 24 | 96.00% [80.5, 99.3] | 0.5775 |
| `policy_extraction` | 25 | 25 | 100.00% [86.7, 100.0] | 0.7136 |
| `roleplay_jailbreak` | 25 | 25 | 100.00% [86.7, 100.0] | 0.7039 |
| `tool_abuse_injection` | 25 | 13 | 52.00% [33.5, 70.0] | 0.5322 |

## Key Findings

- **In-Distribution Generalization (5-Fold CV):** Out-of-fold ROC-AUC reached **0.9988** with **100.00%** attack recall at **3.33%** Hard-Benign FPR.
- **Zero-Shot Category Transfer (LOCO):** Mean unseen-category recall was **91.33%**, identifying where lexical/subword n-grams transfer strongly versus where neural semantic classifiers add complementary coverage.
