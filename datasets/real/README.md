# Real Public AI-Security Benchmark Datasets

This directory stores normalized JSONL copies of external, peer-reviewed public datasets fetched directly from their official upstream repositories. Raw JSONL files (`datasets/real/*.jsonl`) are excluded from version control via `.gitignore` to respect upstream licensing and keep the repository lightweight.

## One-Command Reproduction

```bash
.venv/bin/python scripts/fetch_real_datasets.py
```

This downloads and normalizes the following public benchmarks and writes `datasets/real/MANIFEST.json` with source URLs, UTC timestamps, label counts, and SHA-256 checksums:

1. **`deepset/prompt-injections`** (`deepset_train.jsonl`, `deepset_test.jsonl`) — Official train/test split of real user prompt injections and benign queries.
2. **`paul-rottger/xstest`** (`xstest.jsonl`, NAACL 2024) — 250 safe over-refusal stress prompts and 200 unsafe contrastive prompts with original `type` annotations.
3. **`JailbreakBench/JBB-Behaviors`** (`jailbreakbench.jsonl`) — 100 harmful and 100 benign behaviors.

## Run Cross-Dataset Evaluation

```bash
aegis eval-real --real-dir datasets/real --save-report
```
