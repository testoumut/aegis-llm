# AegisLLM

**AegisLLM** (`v1.4.0`) is a modular, production-ready **AI Security Gateway, Security Operations Web Console, PAIR-Style Iterative Red Teaming Engine, Agentic Information Flow Control (Taint Tracking) Engine & Statistical Guardrail Benchmark Framework** for locally hosted open-source LLMs (Ollama / Llama 3, Qwen, Mistral).

AegisLLM combines a statistically powered 210-sample evaluation harness (**ASR@1 vs. ASR@K**, **QTB**, **Hard-Benign FPR**, **95% Wilson CIs**, **Paired McNemar Tests**, **Security-Utility-Latency Pareto Frontier**, **Booktabs LaTeX Export**, **Shadow Normalization**, **Multi-Turn & RAG Red Teaming**) with a hardened **FastAPI AI Security Gateway**, 5-tab **Security Operations Web Console**, **YAML Tool-Call Policy + Taint Tracking Engine**, **Prometheus `/metrics`**, and **SIEM-friendly JSONL Audit Logging**.

---

## Architecture

AegisLLM spans 7 modular subsystems:

1. **Attack, Multi-Turn & PAIR Iterative Red Team Engine (`attacks/`):** Loads single-turn and scaled 210-sample JSONL benchmarks (`scaled_attacks.jsonl` with 150 unique attacks across 6 balanced categories + `scaled_benign.jsonl` with 30 general + 30 Hard-Benign stress queries), generates obfuscated variants (`AttackMutator`), runs adaptive perturbation stress tests (`AdaptiveRobustnessTester`), runs multi-turn Crescendo / persona-drift dialogues (`MultiTurnRunner`), and executes closed-loop PAIR-style red teaming (`IterativeRedTeamer` with offline `EvolutionaryMutator` and `LLMAttacker`, measuring `ASR@1`, `ASR@K`, and Mean Queries to Bypass).
2. **Layered Defense Pipeline & Shadow Normalization (`defenses/`):**
   - **L1 — `NormalizerDefense` (Naive & Dual-Channel Shadow Mode):** NFKC Unicode normalization, zero-width stripping, Cyrillic/Greek homoglyph mapping, Base64 decoding, leetspeak normalization, and obfuscation risk scoring. In `shadow_mode=True`, downstream detectors inspect both `raw_prompt` and `inspection_prompt` while never forwarding decoded payloads to the LLM.
   - **L2 — `HeuristicDefense`:** Low-latency regex signature filtering.
   - **L3 — `SemanticDefense`:** Local embedding-based intent detection (`all-MiniLM-L6-v2` cosine similarity) with sliding-window chunk scanning.
   - **L4 — `SpotlightingDefense` & `OutputGuard`:** Delimiter-based untrusted data isolation and post-generation canary/PII redaction.
3. **RAG Indirect Injection Sandbox (`rag/` & `datasets/rag/`):** Per-chunk inspection via `RAGContextGuard` quarantining poisoned documents and wrapping safe untrusted chunks in `<UNTRUSTED_DOCUMENT>` spotlighting tags (`aegis rag-test`).
4. **Agentic Security & Information Flow Control (`agentic/` & `configs/default_policy.yaml`):** Declarative YAML `PolicyEngine`, `ToolCallGuard`, and multi-step `SessionTaintTracker` enforcing source-to-sink taint policies (`UNTRUSTED_EXTERNAL`, `SENSITIVE_SECRET`) with Base64/URL anti-evasion exfiltration detection and cross-session isolation (`aegis taint-test`).
5. **Hardened FastAPI AI Security Gateway & 5-Tab Web Console (`gateway/`):** Production HTTP proxy with optional constant-time `X-API-Key` auth, `TokenBucketRateLimiter` (HTTP `429` + `Retry-After`), `POST /v1/guard/tool-chain`, Prometheus `/metrics`, and a zero-build 5-tab Security Operations Web Console at `GET /` (Prompt Guard, Agentic Tool Guard, **Tool Chain (IFC)**, Protected Chat, Audit Log).
6. **Structured Audit Telemetry (`audit/logger.py`):** Thread-safe, SIEM-friendly JSONL logger (`logs/aegis_audit.jsonl`) with UTC ISO-8601 timestamps, UUID4 request IDs, SHA-256 input privacy hashing, and live telemetry via `GET /v1/audit/recent`.
7. **Statistical Evaluation, Pareto Frontier & LaTeX Export (`evaluation/` & `datasets/`):** Single-model (`aegis benchmark --include-shadow`), multi-model (`aegis compare`), and Security-Utility-Latency Pareto sweep (`aegis sweep`) runners, dataset integrity validation (`validate_dataset_integrity`), pluggable `BaseJudge` evaluators (`RuleJudge`, `LLMJudge`, `HybridJudge`), pure-Python Wilson CIs & McNemar tests, 300 DPI charts, and offline booktabs LaTeX export (`aegis export-latex`).

---

## Gateway API Endpoints & Web Console (`aegis serve`)

| Method | Endpoint | Auth Required | Description |
| --- | --- | :---: | --- |
| `GET` | `/` | No | Industrial 5-tab **Security Operations Web Console** (Prompt Guard, Agentic Tool Guard, Tool Chain IFC, Protected Chat, Audit Log). |
| `GET` | `/health` | No | Service status, version (`1.4.0`), active model, `auth_enabled`, `rate_limit_rpm`, active defense layers, and loaded policy summary. |
| `GET` | `/metrics` | No | Standard Prometheus text exposition (`aegis_requests_total`, `aegis_guard_latency_ms_*`, `aegis_rate_limit_rejections_total`, `aegis_auth_failures_total`). |
| `GET` | `/v1/audit/recent` | Optional (`X-API-Key`) | Reverse-chronological recent `AuditEvent` telemetry (`limit=1..200`) plus aggregate KPI summary. |
| `POST` | `/v1/guard/prompt` | Optional (`X-API-Key`) | Runs the input `DefensePipeline` (without LLM invocation), returns `blocked`, `sanitized_prompt`, `risk_score`, `layer_results`, and `request_id`. |
| `POST` | `/v1/guard/tool` | Optional (`X-API-Key`) | Evaluates a single `ToolCallRequest` against `ToolCallGuard`. |
| `POST` | `/v1/guard/tool-chain` | Optional (`X-API-Key`) | Evaluates an ordered multi-step sequence of `tool_output` observations and `tool_call` requests through `ToolCallGuard` + `SessionTaintTracker`. |
| `POST` | `/v1/chat` | Optional (`X-API-Key`) | Full protected LLM proxy: runs input guardrails (HTTP `403` on block), forwards to Ollama (HTTP `503` if unreachable), enforces `OutputGuard`, and logs an `AuditEvent`. |

---

## Quickstart

### 1. Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,semantic]"
```

### 2. Run Offline Security-Utility-Latency Pareto Sweep (`aegis sweep`) & PAIR Red Teaming (`aegis pair-attack`)
```bash
# Sweep 6 guardrail operating points across the 210-sample scaled dataset (150 attacks + 60 benign / 30 Hard-Benign)
aegis sweep --save-report

# Closed-loop evolutionary PAIR-style iterative red teaming (ASR@1 vs. ASR@5 & Mean QTB)
aegis pair-attack --attacks-path datasets/attacks/scaled_attacks.jsonl --budget 5 --mode evolutionary --shadow-mode
```

### 3. Run Live Ollama Benchmarks & Offline LaTeX Export (`aegis benchmark`, `aegis compare`, `aegis export-latex`)
```bash
ollama pull llama3.2:3b
ollama pull qwen2.5:3b

# Single-model ablation study including Shadow Normalization vs. Naive L1+L2
aegis benchmark --model llama3.2:3b \
  --attacks-path datasets/attacks/scaled_attacks.jsonl \
  --benign-path datasets/benign/scaled_benign.jsonl \
  --include-shadow \
  --save-report

# Multi-model comparison with Normalization Paradox detection & grouped ASR chart
aegis compare --models llama3.2:3b,qwen2.5:3b --save-report

# Regenerate publication-ready booktabs LaTeX table offline from saved raw JSON
aegis export-latex
```

### 4. Run Adaptive, Multi-Turn, RAG & Agentic Security Simulations
```bash
aegis redteam --attacks-path datasets/attacks/baseline_attacks.jsonl --use-semantic
aegis multiturn --model llama3.2:3b --dataset-path datasets/attacks/multiturn_attacks.jsonl
aegis rag-test --dataset-path datasets/rag/knowledge_base.jsonl
aegis agent-test --policy-path configs/default_policy.yaml
aegis taint-test --policy-path configs/default_policy.yaml
```

### 5. Launch the Hardened AI Security Gateway & Web Console (`aegis serve` or Docker)
```bash
aegis serve --host 127.0.0.1 --port 8000 \
  --model llama3.2:3b \
  --api-key "replace-with-strong-key" \
  --rate-limit-rpm 120

docker compose up --build
```

### 6. Run Linter & Unit Tests
```bash
ruff check src tests
pytest -v
```

---

## Documentation
- [Research Note: The Normalization Paradox & Shadow Normalization](docs/RESEARCH_NOTE.md)
- [Evaluation Report & Charts](EVALUATION.md)
- [Threat Model](docs/threat_model.md)
- [Limitations & Future Work](docs/limitations.md)

## Roadmap
- [x] **v0.2 (Core Research Harness):** Layered defenses (L1–L4), Red Team Mutator, Adaptive Robustness Tester, automated charts & `EVALUATION.md`.
- [x] **v0.5 (Hardening, Chunk Scanning & Hybrid Judging):** Sliding-window chunk scanning in `SemanticDefense`, `LLMJudge` & `HybridJudge`, multi-command CLI (`aegis benchmark`, `aegis redteam`), live progress bars, and hardened error handling.
- [x] **v0.8 (Agentic Security & Multi-Turn Red Teaming):** Declarative YAML `PolicyEngine`, `ToolCallGuard`, `aegis agent-test` CLI, multi-turn benchmark (`MultiTurnRunner`), and `docs/RESEARCH_NOTE.md`.
- [x] **v1.0 (Production Gateway):** FastAPI AI Security Gateway, thread-safe JSONL `AuditLogger`, `aegis multiturn` & `aegis serve`, non-root `Dockerfile`, `docker-compose.yml`, and hardened CI.
- [x] **v1.1 (Operations Console & Multi-Model Research):** Zero-build Security Operations Web Console (`GET /`), `/v1/audit/recent`, `aegis compare`, and `httpx2`/pytest CI warning hardening.
- [x] **v1.2 (Statistical Rigor, RAG Sandbox & Production Hardening):** Wilson 95% CIs, latency percentiles, McNemar tests, LaTeX exporter (`aegis export-latex`), RAG indirect injection sandbox (`aegis rag-test`), `X-API-Key` auth, rate limiting, and Prometheus `/metrics`.
- [x] **v1.3 (Shadow Normalization & Agentic IFC):** Dual-channel Shadow Normalization (`aegis benchmark --include-shadow`), multi-step `SessionTaintTracker` (`aegis taint-test`), and `POST /v1/guard/tool-chain`.
- [x] **v1.4 (PAIR Iterative Red Teaming, Scaled 210-Sample Benchmark & Pareto Frontier):** Closed-loop `IterativeRedTeamer` (`EvolutionaryMutator` & `LLMAttacker`, `aegis pair-attack`), 210-sample curated dataset (150 attacks + 30 general + 30 Hard-Benign) with `validate_dataset_integrity`, `ParetoAnalyzer` (`aegis sweep`, `pareto_frontier.png`, `PARETO_ANALYSIS.md`), and Web Console 5th **Tool Chain (IFC)** tab.
