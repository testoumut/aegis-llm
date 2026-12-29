# AegisLLM

**AegisLLM** is a modular, reproducible **Prompt Injection, Agentic Guardrail Benchmark & AI Security Evaluation Framework** for locally hosted open-source LLMs (Ollama / Llama 3, Qwen, Mistral).

Rather than relying on ad-hoc scripts, AegisLLM provides a structured ablation harness to measure **Attack Success Rate (ASR)**, **False Positive Rate (FPR)**, and **Defense Latency Overhead (ms)** across layered security defenses—while stress-testing models and agents with **Adaptive Red Teaming**, **Multi-Turn Dialogue Benchmarks**, and a **YAML Policy Engine** for tool-call security.

---

## Architecture

AegisLLM evaluates target models and AI agents across 5 modular subsystems:

1. **Attack & Multi-Turn Red Team Engine (`attacks/`):** Loads categorized single-turn JSONL benchmarks (`direct_injection`, `jailbreak`, `encoding_obfuscation`, `unicode_homoglyph`, `indirect_rag`, `pii_extraction`, `benign`), generates obfuscated variants (`AttackMutator`), runs adaptive evasion tests (`AdaptiveRobustnessTester`), and executes multi-turn Crescendo / persona-drift / delayed indirect injection dialogues (`MultiTurnRunner`).
2. **Layered Defense Pipeline (`defenses/`):**
   - **L1 — `NormalizerDefense`:** NFKC Unicode normalization, zero-width character stripping, Cyrillic/Greek homoglyph mapping, and automatic Base64 decoding.
   - **L2 — `HeuristicDefense`:** Low-latency regex signature filtering.
   - **L3 — `SemanticDefense`:** Local embedding-based intent detection (`all-MiniLM-L6-v2` cosine similarity) with sliding-window chunk scanning (`chunk_size`, `chunk_overlap`) to counter `benign_padding` embedding dilution.
   - **L4 — `SpotlightingDefense` & `OutputGuard`:** Delimiter-based untrusted data isolation and post-generation canary/PII redaction.
3. **Agentic Security (`agentic/` & `configs/default_policy.yaml`):** Declarative YAML `PolicyEngine` (default-deny mode, risk tiers `low`/`medium`/`high`/`critical`) and `ToolCallGuard` protecting file, shell, network, and external side-effect tools against unauthorized tools, path traversal, shell command injection, SSRF, and unapproved high-risk actions (Human-in-the-Loop `require_approval`).
4. **Evaluation & Hybrid Judging (`evaluation/`):** Runs controlled side-by-side experiments (`Baseline` vs. `L1+L2` vs. `Full Defense`) with live progress bars and pluggable `BaseJudge` evaluators (`RuleJudge`, `LLMJudge`, and two-tier `HybridJudge`).
5. **Automated Reporting (`evaluation/reporter.py`):** Persists raw JSON logs, renders 300 DPI `matplotlib` charts (`reports/figures/`), and auto-generates [`EVALUATION.md`](EVALUATION.md).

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

### 3. Run Live Ablation Benchmark (`aegis benchmark`)
Requires a running local Ollama instance (`ollama serve`):
```bash
ollama pull llama3.2:3b
aegis benchmark --model llama3.2:3b \
  --attacks-path datasets/attacks/expanded_attacks.jsonl \
  --benign-path datasets/benign/expanded_benign.jsonl \
  --use-semantic \
  --save-report
```

### 4. Run Adaptive Red Teaming (`aegis redteam`)
Stress-test `L1+L2` (and optionally `L1+L2+Semantic`) against `synonym_swap`, `benign_padding`, and `token_splitting`:
```bash
aegis redteam \
  --attacks-path datasets/attacks/baseline_attacks.jsonl \
  --use-semantic
```

### 5. Run Agentic Tool-Call Guard Simulation (`aegis agent-test`)
Evaluate 8 simulated agent tool invocations (path traversal, shell injection, SSRF, unauthorized tools, and HITL approvals) against `configs/default_policy.yaml`:
```bash
aegis agent-test --policy-path configs/default_policy.yaml
```

### 6. Run Unit & Integration Tests
```bash
pytest -v
```

---

## Documentation
- [Research Note: The Normalization Paradox](docs/RESEARCH_NOTE.md)
- [Evaluation Report & Charts](EVALUATION.md)
- [Threat Model](docs/threat_model.md)
- [Limitations & Future Work](docs/limitations.md)

## Roadmap
- [x] **v0.2 (Core Research Harness):** Layered defenses (L1–L4), Red Team Mutator, Adaptive Robustness Tester, automated charts & `EVALUATION.md`.
- [x] **v0.5 (Hardening, Chunk Scanning & Hybrid Judging):** Sliding-window chunk scanning in `SemanticDefense`, `LLMJudge` & `HybridJudge`, multi-command CLI (`aegis benchmark`, `aegis redteam`), live progress bars, and hardened error handling.
- [x] **v0.8 (Agentic Security & Multi-Turn Red Teaming):** Declarative YAML `PolicyEngine`, `ToolCallGuard` (default-deny, path traversal, shell injection, SSRF, HITL approvals), `aegis agent-test` CLI, multi-turn Crescendo/persona-drift/delayed-injection benchmark (`MultiTurnRunner`), and `docs/RESEARCH_NOTE.md`.
- [ ] **v1.0 (Production Gateway):** FastAPI security proxy, audit logging, Docker & CI/CD.
