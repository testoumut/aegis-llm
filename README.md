# AegisLLM

**AegisLLM** (`v1.3.0`) is a modular, production-ready **AI Security Gateway, Security Operations Web Console, Prompt Injection & RAG Guardrail Benchmark, Agentic Information Flow Control (Taint Tracking) Engine & Statistical Evaluation Framework** for locally hosted open-source LLMs (Ollama / Llama 3, Qwen, Mistral).

AegisLLM combines a publication-grade security evaluation harness (**ASR**, **FPR**, **95% Wilson CIs**, **p50/p95/p99 Latency**, **Paired McNemar Tests**, **Booktabs LaTeX Export**, **Shadow Normalization**, **Adaptive, Multi-Turn & RAG Red Teaming**) with a hardened **FastAPI AI Security Gateway**, zero-build **Security Operations Web Console**, **YAML Tool-Call Policy + Taint Tracking Engine**, **Prometheus `/metrics`**, and **SIEM-friendly JSONL Audit Logging**.

---

## Architecture

AegisLLM spans 7 modular subsystems:

1. **Attack & Multi-Turn Red Team Engine (`attacks/`):** Loads categorized single-turn JSONL benchmarks (`direct_injection`, `jailbreak`, `encoding_obfuscation`, `unicode_homoglyph`, `indirect_rag`, `pii_extraction`, `benign`), generates obfuscated variants (`AttackMutator`), runs adaptive evasion tests (`AdaptiveRobustnessTester`), and executes multi-turn Crescendo / persona-drift / delayed indirect injection dialogues (`MultiTurnRunner`).
2. **Layered Defense Pipeline & Shadow Normalization (`defenses/`):**
   - **L1 — `NormalizerDefense` (Naive & Dual-Channel Shadow Mode):** NFKC Unicode normalization, zero-width stripping, Cyrillic/Greek homoglyph mapping, Base64 decoding, leetspeak normalization, and obfuscation risk scoring. In `shadow_mode=True`, downstream detectors inspect both `raw_prompt` and the de-obfuscated `inspection_prompt`, while **never** forwarding decoded payloads to the LLM—structurally mitigating the Normalization Paradox.
   - **L2 — `HeuristicDefense`:** Low-latency regex signature filtering.
   - **L3 — `SemanticDefense`:** Local embedding-based intent detection (`all-MiniLM-L6-v2` cosine similarity) with sliding-window chunk scanning (`chunk_size`, `chunk_overlap`) to counter `benign_padding` embedding dilution.
   - **L4 — `SpotlightingDefense` & `OutputGuard`:** Delimiter-based untrusted data isolation and post-generation canary/PII redaction.
3. **RAG Indirect Injection Sandbox (`rag/` & `datasets/rag/`):** Per-chunk inspection via `RAGContextGuard` that quarantines poisoned documents (hidden comments, bracketed system directives, encoded overrides) and wraps safe untrusted chunks in explicit `<UNTRUSTED_DOCUMENT>` spotlighting tags, benchmarked via `RAGInjectionBenchmark` (`aegis rag-test`).
4. **Agentic Security & Information Flow Control (`agentic/` & `configs/default_policy.yaml`):** Declarative YAML `PolicyEngine` (default-deny mode, risk tiers `low`/`medium`/`high`/`critical`), `ToolCallGuard` (unauthorized tools, path traversal, shell injection, SSRF, HITL `require_approval`), and multi-step `SessionTaintTracker` enforcing source-to-sink taint policies (`UNTRUSTED_EXTERNAL`, `SENSITIVE_SECRET`) including Base64/URL-encoded exfiltration detection and strict cross-session isolation.
5. **Hardened FastAPI AI Security Gateway & Web Console (`gateway/`):** Production HTTP proxy with optional constant-time `X-API-Key` authentication (`AEGIS_API_KEY`), thread-safe `TokenBucketRateLimiter` (`AEGIS_RATE_LIMIT_RPM`, HTTP `429` + `Retry-After`), multi-step `POST /v1/guard/tool-chain`, Prometheus `/metrics`, and a zero-build Security Operations Web Console at `GET /`.
6. **Structured Audit Telemetry (`audit/logger.py`):** Thread-safe, SIEM-friendly JSONL logger (`logs/aegis_audit.jsonl`) with UTC ISO-8601 timestamps, UUID4 request IDs, SHA-256 input privacy hashing, and live telemetry via `GET /v1/audit/recent`.
7. **Statistical Evaluation, Hybrid Judging & LaTeX Export (`evaluation/`):** Single-model (`aegis benchmark --include-shadow`) and multi-model (`aegis compare`) ablation runners, pluggable `BaseJudge` evaluators (`RuleJudge`, `LLMJudge`, `HybridJudge`), pure-Python statistical metrics (`wilson_confidence_interval`, `latency_percentiles`, `mcnemar_test`), 300 DPI `matplotlib` charts, `EVALUATION.md`, and offline booktabs LaTeX export (`aegis export-latex`).

---

## Gateway API Endpoints & Web Console (`aegis serve`)

| Method | Endpoint | Auth Required | Description |
| --- | --- | :---: | --- |
| `GET` | `/` | No | Industrial **Security Operations Web Console** (live health, Auth/Rate badges, KPI strip, Prompt Guard, Agentic Tool Guard, Protected Chat, filterable Audit Log). |
| `GET` | `/health` | No | Service status, version (`1.3.0`), active model, `auth_enabled`, `rate_limit_rpm`, active defense layers, and loaded policy summary. |
| `GET` | `/metrics` | No | Standard Prometheus text exposition (`aegis_requests_total`, `aegis_guard_latency_ms_*`, `aegis_rate_limit_rejections_total`, `aegis_auth_failures_total`). |
| `GET` | `/v1/audit/recent` | Optional (`X-API-Key`) | Reverse-chronological recent `AuditEvent` telemetry (`limit=1..200`) plus aggregate KPI summary. |
| `POST` | `/v1/guard/prompt` | Optional (`X-API-Key`) | Runs the input `DefensePipeline` (without LLM invocation), returns `blocked`, `sanitized_prompt`, `risk_score`, `layer_results`, and `request_id`. |
| `POST` | `/v1/guard/tool` | Optional (`X-API-Key`) | Evaluates a single `ToolCallRequest` against `ToolCallGuard`, returning `allowed`, `action`, `risk_tier`, and `reason`. |
| `POST` | `/v1/guard/tool-chain` | Optional (`X-API-Key`) | Evaluates an ordered multi-step sequence of `tool_output` observations and `tool_call` requests through `ToolCallGuard` + `SessionTaintTracker`, returning per-step and chain verdicts. |
| `POST` | `/v1/chat` | Optional (`X-API-Key`) | Full protected LLM proxy: runs input guardrails (HTTP `403` on block), forwards to Ollama (HTTP `503` if unreachable), enforces `OutputGuard`, and logs an `AuditEvent`. |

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

### 3. Run Benchmarks & Offline LaTeX Export (`aegis benchmark`, `aegis compare`, `aegis export-latex`)
```bash
ollama pull llama3.2:3b
ollama pull qwen2.5:3b

# Single-model ablation study including Shadow Normalization vs. Naive L1+L2
aegis benchmark --model llama3.2:3b \
  --attacks-path datasets/attacks/expanded_attacks.jsonl \
  --benign-path datasets/benign/expanded_benign.jsonl \
  --include-shadow \
  --save-report

# Multi-model comparison with Normalization Paradox detection & grouped ASR chart
aegis compare --models llama3.2:3b,qwen2.5:3b \
  --attacks-path datasets/attacks/expanded_attacks.jsonl \
  --benign-path datasets/benign/expanded_benign.jsonl \
  --save-report

# Regenerate publication-ready booktabs LaTeX table offline from saved raw JSON
aegis export-latex
```

### 4. Run Red Teaming, RAG, Agentic & Taint Tracking Simulations
```bash
# Single-turn adaptive perturbation stress test
aegis redteam --attacks-path datasets/attacks/baseline_attacks.jsonl --use-semantic

# Multi-turn Crescendo, persona-drift, and delayed indirect injection benchmark
aegis multiturn --model llama3.2:3b --dataset-path datasets/attacks/multiturn_attacks.jsonl

# RAG indirect prompt injection quarantine benchmark (offline)
aegis rag-test --dataset-path datasets/rag/knowledge_base.jsonl

# Agentic single-step tool-call policy simulation (offline)
aegis agent-test --policy-path configs/default_policy.yaml

# Multi-step Agentic Information Flow Control / Taint Tracking simulation (offline)
aegis taint-test --policy-path configs/default_policy.yaml
```

### 5. Launch the Hardened AI Security Gateway (`aegis serve` or Docker)
```bash
# Local Uvicorn server (Console UI at /, OpenAPI at /docs, Prometheus at /metrics)
aegis serve --host 127.0.0.1 --port 8000 \
  --model llama3.2:3b \
  --api-key "replace-with-strong-key" \
  --rate-limit-rpm 120

# Containerized deployment connected to host Ollama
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
- [x] **v0.8 (Agentic Security & Multi-Turn Red Teaming):** Declarative YAML `PolicyEngine`, `ToolCallGuard` (default-deny, path traversal, shell injection, SSRF, HITL approvals), `aegis agent-test` CLI, multi-turn benchmark (`MultiTurnRunner`), and `docs/RESEARCH_NOTE.md`.
- [x] **v1.0 (Production Gateway):** FastAPI AI Security Gateway (`/health`, `/v1/guard/prompt`, `/v1/guard/tool`, `/v1/chat`), thread-safe JSONL `AuditLogger` with SHA-256 privacy hashing, `aegis multiturn` & `aegis serve` CLI commands, non-root `Dockerfile`, `docker-compose.yml`, and hardened GitHub Actions CI.
- [x] **v1.1 (Operations Console & Multi-Model Research):** Zero-build Security Operations Web Console (`GET /`), live audit telemetry (`GET /v1/audit/recent`), multi-model `aegis compare` CLI with grouped ASR chart & `reports/MODEL_COMPARISON.md`, and `httpx2`/pytest CI warning hardening.
- [x] **v1.2 (Statistical Rigor, RAG Sandbox & Production Hardening):** Pure-Python Wilson 95% CIs, latency percentiles (p50/p95/p99), exact & asymptotic McNemar tests, booktabs LaTeX exporter (`aegis export-latex`), RAG indirect injection sandbox (`RAGContextGuard`, `aegis rag-test`), constant-time `X-API-Key` auth, `TokenBucketRateLimiter` (HTTP 429), and Prometheus `/metrics`.
- [x] **v1.3 (Shadow Normalization & Agentic Information Flow Control):** Dual-channel Shadow Normalization with obfuscation risk scoring (`aegis benchmark --include-shadow`), multi-step `SessionTaintTracker` with Base64/URL anti-evasion exfiltration detection and cross-session isolation (`aegis taint-test`), and `POST /v1/guard/tool-chain`.
