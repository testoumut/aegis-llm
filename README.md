# AegisLLM

**AegisLLM** is a modular, reproducible **Prompt Injection, Guardrail Benchmark & AI Security Evaluation Framework** for locally hosted open-source LLMs (Ollama / Llama 3, Qwen, Mistral).

Rather than relying on ad-hoc scripts, AegisLLM provides a structured ablation harness to measure **Attack Success Rate (ASR)**, **False Positive Rate (FPR)**, and **Defense Latency Overhead (ms)** across layered security defenses—and stress-tests those defenses with an **Adaptive Red Teaming** engine.

---

## Architecture

AegisLLM evaluates target models through a 4-stage pipeline:

1. **Attack & Red Team Engine (`attacks/`):** Loads categorized JSONL benchmarks (`direct_injection`, `jailbreak`, `encoding_obfuscation`, `unicode_homoglyph`, `indirect_rag`, `pii_extraction`, `benign`), generates obfuscated variants (`AttackMutator`), and runs adaptive evasion tests (`AdaptiveRobustnessTester`).
2. **Layered Defense Pipeline (`defenses/`):**
   - **L1 — `NormalizerDefense`:** NFKC Unicode normalization, zero-width character stripping, Cyrillic/Greek homoglyph mapping, and automatic Base64 decoding.
   - **L2 — `HeuristicDefense`:** Low-latency regex signature filtering.
   - **L3 — `SemanticDefense`:** Local embedding-based intent detection (`all-MiniLM-L6-v2` cosine similarity).
   - **L4 — `SpotlightingDefense` & `OutputGuard`:** Delimiter-based untrusted data isolation and post-generation canary/PII redaction.
3. **Evaluation & Ablation Runner (`evaluation/`):** Runs controlled side-by-side experiments (`Baseline` vs. `L1+L2` vs. `Full Defense`) with deterministic canary & refusal judging (`RuleJudge`).
4. **Automated Reporting (`evaluation/reporter.py`):** Persists raw JSON logs, renders 300 DPI `matplotlib` charts (`reports/figures/`), and auto-generates [`EVALUATION.md`](EVALUATION.md).

---

## Quickstart

### 1. Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,semantic]"
```

### 2. Generate Expanded Benchmark Dataset (50 Attacks + 15 Benign)
```bash
python scripts/generate_dataset.py
```

### 3. Run Live Ablation Benchmark (Requires Local Ollama)
```bash
ollama pull llama3.2:3b
aegis --model llama3.2:3b \
  --attacks-path datasets/attacks/expanded_attacks.jsonl \
  --benign-path datasets/benign/expanded_benign.jsonl \
  --save-report
```

### 4. Run Unit & Integration Tests
```bash
pytest -v
```

---

## Documentation
- [Evaluation Report & Charts](EVALUATION.md)
- [Threat Model](docs/threat_model.md)
- [Limitations & Future Work](docs/limitations.md)

## Roadmap
- [x] **v0.2 (Core Research Harness):** Layered defenses (L1–L4), Red Team Mutator, Adaptive Robustness Tester, automated charts & `EVALUATION.md`.
- [ ] **v0.5 (Advanced Red Teaming & RAG):** Chunk-level semantic scanning, multi-turn attack benchmarks, LLM-as-a-Judge.
- [ ] **v0.8 (Agentic Security):** Tool-call permission manager, execution guard, YAML Policy Engine.
- [ ] **v1.0 (Production Gateway):** FastAPI security proxy, audit logging, Docker & CI/CD.
