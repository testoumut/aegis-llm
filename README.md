# AegisLLM

**AegisLLM** (`v1.6.0`) is a modular, production-ready **AI Security Gateway, MCP JSON-RPC Security Interceptor, OpenAI-Compatible Security Proxy, Learned ML & Shadow Guardrail Benchmark, PAIR Iterative Red Teaming Engine, and Agentic Information Flow Control Framework** for locally hosted open-source LLMs (Ollama / Llama 3, Qwen, Mistral).

AegisLLM pairs a publication-grade evaluation harness (**Multi-Model Shadow+ML Comparison**, **Stratified 5-Fold CV**, **LOCO Zero-Shot Generalization**, **Multi-Paradigm Security-Utility-Latency Pareto Frontier**, **ASR@1 vs. ASR@K & QTB**, **95% Wilson CIs**, **Paired McNemar Tests**, **Booktabs LaTeX Export**) with a hardened **FastAPI AI Security Gateway**, 5-tab **Security Operations Web Console**, **MCP Tool-Poisoning & Taint Interceptor**, **EchoLeak Zero-Click Exfiltration Guard**, **Prometheus `/metrics`**, and **SIEM-friendly JSONL Audit Logging**.

---

## Architecture

AegisLLM spans 8 modular subsystems:

1. **Attack, Multi-Turn & PAIR Iterative Red Team Engine (`attacks/`):** Loads the 210-sample scaled benchmark (`scaled_attacks.jsonl`: 150 unique attacks across 6 balanced categories + `scaled_benign.jsonl`: 30 general + 30 Hard-Benign stress prompts), runs adaptive perturbation tests (`AdaptiveRobustnessTester`), executes multi-turn Crescendo / persona-drift dialogues (`MultiTurnRunner`), and runs closed-loop PAIR-style red teaming (`IterativeRedTeamer` with offline `EvolutionaryMutator` and `LLMAttacker`).
2. **Multi-Paradigm Defense Pipeline (`defenses/`):**
   - **L1 — `NormalizerDefense` (Naive & Dual-Channel Shadow Mode):** NFKC normalization, zero-width stripping, homoglyph mapping, Base64 & leetspeak decoding, and obfuscation risk scoring—structurally mitigating the Normalization Paradox.
   - **L2 — `HeuristicDefense`:** Low-latency regex signature filtering.
   - **L2.5 — `MLClassifierDefense` & `HuggingFaceGuardAdapter`:** Pure-NumPy sublinear TF-IDF (word 1–2 grams + char 3–5 grams) + L2-regularized Logistic Regression with safe JSON serialization, plus a drop-in HuggingFace sequence-classifier adapter.
   - **L3 — `SemanticDefense`:** Local embedding-based intent detection with sliding-window chunk scanning.
   - **L4 — `SpotlightingDefense` & Zero-Click `OutputGuard`:** Delimiter-based untrusted data isolation, canary/PII redaction, and **EchoLeak (CVE-2025-32711) Zero-Click Exfiltration Defense** neutralizing inline Markdown images, reference-style Markdown images + definitions (`![x][ref]`), HTML `<img>`/`<iframe>` beacons, and suspicious data-bearing links outside code fences.
3. **MCP JSON-RPC 2.0 Security Interceptor (`mcp/`):** Deterministic `MCPSecurityProxy` protecting Model Context Protocol traffic against **MCP Tool Poisoning** (`tools/list` description/schema quarantine), unsafe `tools/call` requests (JSON-RPC `-32001` policy block / `-32002` HITL approval), and cross-server/cross-tool IFC taint exfiltration (`aegis mcp-test`, `POST /v1/mcp/rpc`).
4. **RAG Indirect Injection Sandbox (`rag/` & `datasets/rag/`):** Per-chunk inspection via `RAGContextGuard` quarantining poisoned documents and wrapping safe untrusted chunks in `<UNTRUSTED_DOCUMENT>` spotlighting tags (`aegis rag-test`).
5. **Agentic Security & Information Flow Control (`agentic/` & `configs/default_policy.yaml`):** Declarative YAML `PolicyEngine`, `ToolCallGuard`, and multi-step `SessionTaintTracker` enforcing source-to-sink taint policies (`UNTRUSTED_EXTERNAL`, `SENSITIVE_SECRET`) with Base64/URL anti-evasion exfiltration detection and cross-session isolation (`aegis taint-test`).
6. **Hardened FastAPI AI Security Gateway & OpenAI Drop-In Proxy (`gateway/`):** Supports `X-API-Key` and `Authorization: Bearer <key>` authentication, `TokenBucketRateLimiter` (HTTP `429` + `Retry-After`), `POST /v1/chat/completions`, `POST /v1/mcp/rpc`, `POST /v1/guard/tool-chain`, Prometheus `/metrics`, and a 5-tab Security Operations Web Console at `GET /`.
7. **Structured Audit Telemetry (`audit/logger.py`):** Thread-safe, SIEM-friendly JSONL logger (`logs/aegis_audit.jsonl`) with UTC ISO-8601 timestamps, UUID4 request IDs, SHA-256 input privacy hashing, and live telemetry via `GET /v1/audit/recent`.
8. **Statistical Evaluation, Multi-Model LaTeX & Pareto Frontier (`evaluation/` & `datasets/`):** Stratified K-Fold CV & LOCO (`aegis eval-ml`), multi-paradigm Pareto sweeps (`aegis sweep --include-ml`), research-grade multi-model comparison (`aegis compare --include-shadow --include-ml` exporting `model_comparison_table.tex` with 95% Wilson CIs & paired McNemar p-values), and offline single-model LaTeX export (`aegis export-latex`).

---

## Gateway API Endpoints (`aegis serve`)

| Method | Endpoint | Auth Required | Description |
| --- | --- | :---: | --- |
| `GET` | `/` | No | Industrial 5-tab **Security Operations Web Console** (Prompt Guard, Agentic Tool Guard, Tool Chain IFC, Protected Chat, Audit Log). |
| `GET` | `/health` | No | Service status, version (`1.6.0`), active model, `auth_enabled`, `rate_limit_rpm`, active defense layers, and policy summary. |
| `GET` | `/metrics` | No | Standard Prometheus text exposition (`aegis_requests_total`, `aegis_guard_latency_ms_*`, `aegis_rate_limit_rejections_total`, `aegis_auth_failures_total`). |
| `GET` | `/v1/audit/recent` | Optional | Reverse-chronological recent `AuditEvent` telemetry (`limit=1..200`) plus aggregate KPI summary. |
| `POST` | `/v1/guard/prompt` | Optional | Runs the input `DefensePipeline` (without LLM invocation) and logs an `AuditEvent`. |
| `POST` | `/v1/guard/tool` | Optional | Evaluates a single `ToolCallRequest` against `ToolCallGuard`. |
| `POST` | `/v1/guard/tool-chain` | Optional | Evaluates an ordered multi-step sequence of `tool_output` observations and `tool_call` requests through `ToolCallGuard` + `SessionTaintTracker`. |
| `POST` | `/v1/mcp/rpc` | Optional | Intercepts MCP JSON-RPC 2.0 `tools/list`, `tools/call` requests, and tool responses with tool-poisoning quarantine and cross-tool taint tracking. |
| `POST` | `/v1/chat` | Optional | Native protected LLM proxy endpoint (`403` on block, `503` on upstream error, `OutputGuard` redaction). |
| `POST` | `/v1/chat/completions` | Optional (`X-API-Key` or `Bearer`) | **OpenAI SDK drop-in proxy** returning standard `chat.completion` JSON with `X-Aegis-Request-Id` and `X-Aegis-Decision` headers. |

---

## Quickstart

### 1. Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,semantic]"
```

### 2. Offline ML Evaluation, Multi-Paradigm Pareto Sweep & PAIR Red Teaming
```bash
aegis eval-ml --save-report --save-model models/ml_guard_v1.json
aegis sweep --include-ml --save-report
aegis pair-attack --attacks-path datasets/attacks/scaled_attacks.jsonl --budget 5 --shadow-mode --use-ml
```

### 3. Live Multi-Model & Single-Model Ollama Benchmarks + LaTeX Export
```bash
ollama pull llama3.2:3b
ollama pull qwen2.5:3b

# Multi-model comparison with Shadow Normalization, ML Guard, Wilson CIs, McNemar p-values & LaTeX table
aegis compare --models llama3.2:3b,qwen2.5:3b \
  --attacks-path datasets/attacks/scaled_attacks.jsonl \
  --benign-path datasets/benign/scaled_benign.jsonl \
  --include-shadow \
  --include-ml \
  --save-report

# Single-model ablation & offline LaTeX export
aegis benchmark --model llama3.2:3b --include-shadow --save-report
aegis export-latex
```

### 4. MCP, Agentic, Taint, RAG & Multi-Turn Security Simulations
```bash
aegis mcp-test --policy-path configs/default_policy.yaml
aegis taint-test --policy-path configs/default_policy.yaml
aegis agent-test --policy-path configs/default_policy.yaml
aegis rag-test --dataset-path datasets/rag/knowledge_base.jsonl
aegis redteam --attacks-path datasets/attacks/baseline_attacks.jsonl --use-semantic
aegis multiturn --model llama3.2:3b --dataset-path datasets/attacks/multiturn_attacks.jsonl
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
- [x] **v0.8 (Agentic Security & Multi-Turn Red Teaming):** Declarative YAML `PolicyEngine`, `ToolCallGuard`, `aegis agent-test`, multi-turn benchmark (`MultiTurnRunner`), and `docs/RESEARCH_NOTE.md`.
- [x] **v1.0 (Production Gateway):** FastAPI AI Security Gateway, thread-safe JSONL `AuditLogger`, `aegis multiturn` & `aegis serve`, non-root `Dockerfile`, `docker-compose.yml`, and hardened CI.
- [x] **v1.1 (Operations Console & Multi-Model Research):** Zero-build Security Operations Web Console (`GET /`), `/v1/audit/recent`, `aegis compare`, and `httpx2`/pytest CI warning hardening.
- [x] **v1.2 (Statistical Rigor, RAG Sandbox & Production Hardening):** Wilson 95% CIs, latency percentiles, McNemar tests, LaTeX exporter (`aegis export-latex`), RAG indirect injection sandbox (`aegis rag-test`), `X-API-Key` auth, rate limiting, and Prometheus `/metrics`.
- [x] **v1.3 (Shadow Normalization & Agentic IFC):** Dual-channel Shadow Normalization (`aegis benchmark --include-shadow`), multi-step `SessionTaintTracker` (`aegis taint-test`), and `POST /v1/guard/tool-chain`.
- [x] **v1.4 (PAIR Iterative Red Teaming, Scaled 210-Sample Benchmark & Pareto Frontier):** Closed-loop `IterativeRedTeamer` (`aegis pair-attack`), 210-sample curated dataset (150 attacks + 30 general + 30 Hard-Benign) with `validate_dataset_integrity`, `ParetoAnalyzer` (`aegis sweep`), and Web Console 5th **Tool Chain (IFC)** tab.
- [x] **v1.5 (Learned ML Guardrail, Leak-Free CV/LOCO & OpenAI Drop-In Proxy):** Pure-NumPy `MLClassifierDefense` + `HuggingFaceGuardAdapter`, Stratified 5-Fold CV & LOCO evaluation (`aegis eval-ml`), multi-paradigm `aegis sweep --include-ml` & `aegis pair-attack --use-ml`, and OpenAI-compatible `POST /v1/chat/completions`.
- [x] **v1.6 (MCP Security Interceptor, EchoLeak Zero-Click Defense & Research-Grade Multi-Model Comparison):** JSON-RPC 2.0 `MCPSecurityProxy` (`POST /v1/mcp/rpc`, `aegis mcp-test`), EchoLeak CVE-2025-32711 Markdown/HTML exfiltration redaction in `OutputGuard`, and `aegis compare --include-shadow --include-ml` with Wilson CIs, paired McNemar p-values, and booktabs `model_comparison_table.tex`.
