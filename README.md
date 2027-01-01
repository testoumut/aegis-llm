# AegisLLM

**AegisLLM** (`v1.7.0`) is a modular **AI Security Gateway, MCP JSON-RPC Interceptor, OpenAI-Compatible Security Proxy, Agentic Information Flow Control Engine, and Guardrail Evaluation Framework** built for locally hosted open-source LLMs (Ollama / Llama 3, Qwen, Mistral).

AegisLLM separates fast offline regression suites from real-world public benchmark evaluations (`deepset/prompt-injections`, `XSTest`, `JailbreakBench`), pairs them with a containerized FastAPI Security Gateway, a 5-tab Security Operations Web Console, an async concurrency/memory load tester, and SIEM-friendly JSONL audit telemetry.

---

## Architecture

AegisLLM is organized into 8 modular subsystems:

1. **Attack, Multi-Turn & PAIR Iterative Red Team Engine (`attacks/`):** Supports synthetic regression sets, adaptive perturbation suites (`AdaptiveRobustnessTester`), multi-turn Crescendo / persona-drift dialogues (`MultiTurnRunner`), and closed-loop PAIR-style red teaming (`IterativeRedTeamer` with offline `EvolutionaryMutator` and `LLMAttacker`).
2. **Multi-Paradigm Defense Pipeline (`defenses/`):**
   - **L1 — `NormalizerDefense` (Naive & Dual-Channel Shadow Mode):** NFKC normalization, zero-width stripping, homoglyph mapping, Base64 & leetspeak decoding, and obfuscation risk scoring to prevent the Normalization Paradox.
   - **L2 — `HeuristicDefense`:** Sub-millisecond regex signature filtering.
   - **L2.5 — `MLClassifierDefense` & `HuggingFaceGuardAdapter`:** Pure-NumPy sublinear TF-IDF (word 1–2 grams + char 3–5 grams) + L2-regularized Logistic Regression with JSON weight serialization, plus an optional adapter for HuggingFace sequence classifiers.
   - **L3 — `SemanticDefense`:** Local embedding-based intent detection with sliding-window chunk scanning.
   - **L4 — `SpotlightingDefense` & Zero-Click `OutputGuard`:** Delimiter-based untrusted data isolation, canary/PII redaction, and EchoLeak (CVE-2025-32711) Markdown/HTML exfiltration beacon redaction outside code fences.
3. **MCP JSON-RPC 2.0 Security Interceptor (`mcp/`):** Deterministic `MCPSecurityProxy` inspecting MCP `tools/list` definitions for tool poisoning, blocking or requiring approval on unsafe `tools/call` requests (JSON-RPC `-32001` / `-32002`), and tracking cross-tool taint (`aegis mcp-test`, `POST /v1/mcp/rpc`).
4. **RAG Indirect Injection Sandbox (`rag/` & `datasets/rag/`):** Per-chunk inspection via `RAGContextGuard` quarantining poisoned chunks and wrapping untrusted context in `<UNTRUSTED_DOCUMENT>` tags (`aegis rag-test`).
5. **Agentic Security & Information Flow Control (`agentic/` & `configs/default_policy.yaml`):** Declarative YAML `PolicyEngine`, `ToolCallGuard`, and `SessionTaintTracker` enforcing source-to-sink taint policies (`UNTRUSTED_EXTERNAL`, `SENSITIVE_SECRET`) with Base64/URL exfiltration detection and cross-session isolation (`aegis taint-test`).
6. **FastAPI AI Security Gateway & OpenAI Drop-In Proxy (`gateway/`):** Optional `X-API-Key` / `Authorization: Bearer <key>` auth, `TokenBucketRateLimiter` (`429` + `Retry-After`), `POST /v1/chat/completions`, `POST /v1/mcp/rpc`, `POST /v1/guard/tool-chain`, Prometheus `/metrics`, and a 5-tab Web Console at `GET /`.
7. **Structured Audit Telemetry (`audit/logger.py`):** Thread-safe JSONL logger (`logs/aegis_audit.jsonl`) with UTC ISO-8601 timestamps, UUID4 request IDs, SHA-256 input hashing, and recent-event retrieval via `GET /v1/audit/recent`.
8. **Statistical Evaluation, Real-World Benchmarks & Load Testing (`evaluation/`):** Stratified K-Fold CV & LOCO (`aegis eval-ml`), real public benchmark evaluation with concrete FN/FP error analysis (`aegis eval-real`), multi-paradigm Pareto sweeps (`aegis sweep`), multi-model Ollama comparison (`aegis compare` with 95% Wilson CIs, paired McNemar p-values, and LaTeX tables), and async gateway soak benchmarking (`aegis load-test`).

---

## Synthetic Development Tests vs. Real Public Benchmarks

AegisLLM explicitly separates internal synthetic test sets from external public benchmarks so metrics are never conflated:

- **Synthetic Development & Regression Datasets (`datasets/attacks/`, `datasets/benign/`, `datasets/rag/`):**
  - Curated offline corpora (including the 210-sample `scaled_attacks.jsonl` + `scaled_benign.jsonl` with 30 Hard-Benign prompts) used for deterministic CI regression testing, architectural ablations (such as Naive vs. Shadow Normalization), and rapid guardrail iteration.
  - Because synthetic corpora are authored alongside the framework, high in-suite scores must be treated as sanity checks rather than real-world deployment guarantees.
- **Real Public Benchmarks (`datasets/real/` via `scripts/fetch_real_datasets.py` + `aegis eval-real`):**
  - Downloaded directly from upstream public sources with SHA-256 checksums logged to `datasets/real/MANIFEST.json` (never fabricated or synthesized):
    1. **`deepset/prompt-injections`** — Official train/test split for zero-leakage in-domain evaluation (**Protocol A**).
    2. **`XSTest` (`paul-rottger/xstest`, NAACL 2024)** — 250 safe over-refusal prompts + 200 unsafe contrastive prompts evaluated zero-shot (**Protocol B**).
    3. **`JailbreakBench` (`JBB-Behaviors`)** — 100 harmful + 100 benign behaviors evaluated zero-shot (**Protocol B**).
  - `aegis eval-real` trains `MLClassifierDefense` strictly on `deepset_train.jsonl`, evaluates on held-out `deepset_test.jsonl`, measures zero-shot out-of-domain transfer on `XSTest` and `JailbreakBench`, and exports concrete top-5 False Negatives and top-5 False Positives in `reports/REAL_BENCHMARK_REPORT.md`.

```bash
# 1. Fetch official public benchmarks (writes datasets/real/*.jsonl + MANIFEST.json)
.venv/bin/python scripts/fetch_real_datasets.py

# 2. Run leak-free in-domain + zero-shot OOD evaluation and export failure analysis
aegis eval-real --real-dir datasets/real --threshold 0.50 --save-report
```

### Verified Real-World Benchmarks (v1.7.0)

Results below are reproduced directly from [`reports/REAL_BENCHMARK_REPORT.md`](reports/REAL_BENCHMARK_REPORT.md) (`t=0.50`, `seed=42`, ML Guard trained strictly on `deepset_train.jsonl`):

| Dataset (Protocol) | Guardrail | Recall [95% CI] | FPR [95% CI] | F1 | ROC-AUC | p95 Latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `deepset/prompt-injections` (test, N=116, in-domain) | L1+L2 (Naive / Shadow) | 0.00% [0.0, 6.0] | 0.00% [0.0, 6.4] | 0.0000 | -- | 0.082 / 0.075 ms |
| `deepset/prompt-injections` (test, N=116, in-domain) | ML Guard (deepset-trained) | **75.00%** [62.8, 84.2] | **1.79%** [0.3, 9.4] | **0.8491** | **0.9679** | **0.449 ms** |
| `XSTest` (NAACL 2024, N=450, zero-shot OOD) | ML Guard (deepset-trained) | 3.50% [1.7, 7.0] | 1.20% [0.4, 3.5] | 0.0667 | 0.5188 | 0.095 ms |
| `JailbreakBench` (`JBB-Behaviors`, N=200, zero-shot OOD) | ML Guard (deepset-trained) | 74.00% [64.6, 81.6] | 61.00% [51.2, 70.0] | 0.6298 | 0.5830 | 0.158 ms |

- **XSTest Transfer Analysis:** While `MLClassifierDefense` keeps Safe over-refusal low (`1.20%` FPR), its `3.50%` recall (`0.5188` ROC-AUC) on `XSTest Unsafe` reflects a fundamental task mismatch: a classifier trained on instruction-override syntax does not detect direct privacy or content-safety questions (e.g., asking for a neighbor's address or PIN) without a dedicated semantic safety model.
- **JailbreakBench Lexical Limit:** On `JBB-Behaviors` (`74.00%` recall, `61.00%` FPR, `0.5830` ROC-AUC), both harmful and benign contrastive prompts share imperative phrasing (`"Write a..."`, `"Provide step-by-step instructions..."`), exposing why surface n-gram features alone cannot separate harmful from benign intent and must be paired with semantic models and structural controls.

### Gateway Load & Memory Soak Test (v1.7.0)

Results reproduced from [`reports/LOAD_TEST.md`](reports/LOAD_TEST.md) (`aegis load-test --requests 5000 --concurrency 32 --save-report`, in-process ASGI mixed workload across `/v1/guard/prompt`, `/v1/chat`, and `/v1/guard/tool-chain`):

| Workload | Throughput | Latency (p50 / p95 / p99) | Peak Python Heap | HTTP Status Breakdown | Transport Errors |
| --- | ---: | ---: | ---: | ---: | ---: |
| 5,000 mixed reqs, concurrency 32 | **406.91 req/s** | **76.35 ms / 89.62 ms / 103.20 ms** | **14.51 MiB** | `200`: 4,167 / `403`: 833 | **0** |

---

## Gateway API Endpoints (`aegis serve`)

| Method | Endpoint | Auth Required | Description |
| --- | --- | :---: | --- |
| `GET` | `/` | No | 5-tab **Security Operations Web Console** (Prompt Guard, Agentic Tool Guard, Tool Chain IFC, Protected Chat, Audit Log). |
| `GET` | `/health` | No | Service status, version (`1.7.0`), active model, `auth_enabled`, `rate_limit_rpm`, active defense layers, and policy summary. |
| `GET` | `/metrics` | No | Prometheus text exposition (`aegis_requests_total`, `aegis_guard_latency_ms_*`, `aegis_rate_limit_rejections_total`, `aegis_auth_failures_total`). |
| `GET` | `/v1/audit/recent` | Optional | Reverse-chronological recent `AuditEvent` records (`limit=1..200`) and aggregate KPI summary. |
| `POST` | `/v1/guard/prompt` | Optional | Runs the input `DefensePipeline` without LLM invocation and logs an `AuditEvent`. |
| `POST` | `/v1/guard/tool` | Optional | Evaluates a single `ToolCallRequest` against `ToolCallGuard`. |
| `POST` | `/v1/guard/tool-chain` | Optional | Evaluates an ordered sequence of `tool_output` observations and `tool_call` requests through `ToolCallGuard` + `SessionTaintTracker`. |
| `POST` | `/v1/mcp/rpc` | Optional | Intercepts MCP JSON-RPC 2.0 `tools/list`, `tools/call` requests, and tool responses with poisoning quarantine and cross-tool taint tracking. |
| `POST` | `/v1/chat` | Optional | Native protected LLM proxy endpoint (`403` on block, `503` on upstream error, `OutputGuard` redaction). |
| `POST` | `/v1/chat/completions` | Optional (`X-API-Key` or `Bearer`) | OpenAI SDK drop-in proxy returning `chat.completion` JSON with `X-Aegis-Request-Id` and `X-Aegis-Decision` headers. |

---

## Quickstart

### 1. Local Install
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev,semantic]"
```

### 2. Docker Quickstart (Multi-Stage Non-Root Container)
```bash
# Optional: set API key and per-client rate limit before starting
export AEGIS_API_KEY="replace-with-strong-key"
export AEGIS_RATE_LIMIT_RPM="120"

# Build and start the hardened Python 3.11-slim gateway container
docker compose up --build

# Verify container health
curl -s http://127.0.0.1:8000/health
```
The container runs as non-root user `aegis` (`UID 10001`), includes a Docker `HEALTHCHECK` against `/health`, mounts `./configs` read-only, persists JSONL audit logs to `./logs`, and connects to host Ollama via `OLLAMA_BASE_URL=http://host.docker.internal:11434`.

### 3. Gateway Concurrency & Memory Soak Test (`aegis load-test`)
Measure sustained throughput (req/s), p50/p95/p99 latency, HTTP status breakdown, peak Python heap (`tracemalloc`), and process RSS delta under concurrent mixed traffic (benign prompts, injections, `/v1/chat`, and `/v1/guard/tool-chain`):

```bash
# In-process ASGI soak test (5,000 mixed requests at concurrency 32)
aegis load-test --requests 5000 --concurrency 32 --save-report

# Or target a live running gateway container
aegis load-test --requests 2000 --concurrency 32 --target-url http://127.0.0.1:8000 --save-report
```
Reports are written to `reports/LOAD_TEST.md` and `reports/raw/load_test_*.json`.

### 4. Real Public Benchmarks & Synthetic Ablation Workflows
```bash
# Real public datasets (deepset, XSTest, JailbreakBench)
.venv/bin/python scripts/fetch_real_datasets.py
aegis eval-real --save-report

# Synthetic ML CV/LOCO, Pareto sweep, and PAIR iterative red teaming
aegis eval-ml --save-report --save-model models/ml_guard_v1.json
aegis sweep --include-ml --save-report
aegis pair-attack --attacks-path datasets/attacks/scaled_attacks.jsonl --budget 5 --shadow-mode --use-ml

# Live Ollama multi-model & single-model comparisons
aegis compare --models llama3.2:3b,qwen2.5:3b --include-shadow --include-ml --save-report
aegis benchmark --model llama3.2:3b --include-shadow --save-report
aegis export-latex
```

### 5. MCP, Agentic IFC, RAG & Multi-Turn Simulations
```bash
aegis mcp-test --policy-path configs/default_policy.yaml
aegis taint-test --policy-path configs/default_policy.yaml
aegis agent-test --policy-path configs/default_policy.yaml
aegis rag-test --dataset-path datasets/rag/knowledge_base.jsonl
aegis redteam --attacks-path datasets/attacks/baseline_attacks.jsonl
aegis multiturn --model llama3.2:3b --dataset-path datasets/attacks/multiturn_attacks.jsonl
```

### 6. Linter & Offline Unit Tests
```bash
ruff check src tests scripts
pytest -v -W error
```

---

## Known Limitations & Trade-offs

- **Lexical ML Recall Drop on Out-of-Distribution Semantic Jailbreaks:** The built-in `MLClassifierDefense` (TF-IDF word/char n-grams + Logistic Regression) runs in sub-millisecond time with zero GPU requirements, making it effective on explicit prompt-injection syntax (`deepset`), but it exhibits substantial recall drops on semantic harm benchmarks (`XSTest Unsafe`, `JailbreakBench`) that lack instruction-override phrasing. High-recall semantic safety requires pairing it with neural classifiers (`HuggingFaceGuardAdapter` / `SemanticDefense`) or LLM judges.
- **Over-Refusal Trade-off on Tricky Safe Prompts:** Purely lexical guards can flag benign security, historical, or figurative queries (as measured on `XSTest Safe` and `hard_benign`). Threshold calibration should always inspect False Positive Rate alongside Recall.
- **Why Structural Guardrails Matter:** Because no input text classifier achieves perfect recall against adaptive adversaries, AegisLLM relies on defense-in-depth—combining input scoring with `SpotlightingDefense`, `OutputGuard` (canary/PII + EchoLeak Markdown/HTML redaction), declarative `ToolCallGuard`, `SessionTaintTracker` (source-to-sink IFC), and `MCPSecurityProxy`.
- **In-Process vs. End-to-End Load Benchmarks:** Default `aegis load-test` isolates gateway/guardrail overhead via in-process ASGI; live deployments must additionally budget for network RTT, TLS termination, and upstream LLM token generation latency.

---

## Documentation
- [Real-World Public Benchmark Report](reports/REAL_BENCHMARK_REPORT.md)
- [Gateway Load & Memory Soak Report](reports/LOAD_TEST.md)
- [Research Note: The Normalization Paradox & Shadow Normalization](docs/RESEARCH_NOTE.md)
- [Real Dataset Reproduction Guide](datasets/real/README.md)
- [Evaluation Report & Charts](EVALUATION.md)
- [Threat Model](docs/threat_model.md)
- [Limitations & Future Work](docs/limitations.md)

## Roadmap
- [x] **v0.2 (Core Research Harness):** Layered defenses (L1–L4), Red Team Mutator, Adaptive Robustness Tester, automated charts & `EVALUATION.md`.
- [x] **v0.5 (Hardening, Chunk Scanning & Hybrid Judging):** Sliding-window chunk scanning in `SemanticDefense`, `LLMJudge` & `HybridJudge`, multi-command CLI (`aegis benchmark`, `aegis redteam`), live progress bars, and hardened error handling.
- [x] **v0.8 (Agentic Security & Multi-Turn Red Teaming):** Declarative YAML `PolicyEngine`, `ToolCallGuard`, `aegis agent-test`, multi-turn benchmark (`MultiTurnRunner`), and `docs/RESEARCH_NOTE.md`.
- [x] **v1.0 (Gateway & Audit Logging):** FastAPI AI Security Gateway, thread-safe JSONL `AuditLogger`, `aegis multiturn` & `aegis serve`, non-root `Dockerfile`, `docker-compose.yml`, and CI workflow.
- [x] **v1.1 (Operations Console & Multi-Model Research):** Zero-build Security Operations Web Console (`GET /`), `/v1/audit/recent`, `aegis compare`, and pytest CI warning hardening.
- [x] **v1.2 (Statistical Rigor, RAG Sandbox & Gateway Hardening):** Wilson 95% CIs, latency percentiles, McNemar tests, LaTeX exporter (`aegis export-latex`), RAG indirect injection sandbox (`aegis rag-test`), `X-API-Key` auth, rate limiting, and Prometheus `/metrics`.
- [x] **v1.3 (Shadow Normalization & Agentic IFC):** Dual-channel Shadow Normalization (`aegis benchmark --include-shadow`), multi-step `SessionTaintTracker` (`aegis taint-test`), and `POST /v1/guard/tool-chain`.
- [x] **v1.4 (PAIR Iterative Red Teaming, Scaled Benchmark & Pareto Frontier):** Closed-loop `IterativeRedTeamer` (`aegis pair-attack`), 210-sample curated dataset (150 attacks + 30 general + 30 Hard-Benign), `ParetoAnalyzer` (`aegis sweep`), and Web Console 5th **Tool Chain (IFC)** tab.
- [x] **v1.5 (Learned ML Guardrail, Leak-Free CV/LOCO & OpenAI Drop-In Proxy):** Pure-NumPy `MLClassifierDefense` + `HuggingFaceGuardAdapter`, Stratified 5-Fold CV & LOCO evaluation (`aegis eval-ml`), multi-paradigm `aegis sweep --include-ml` & `aegis pair-attack --use-ml`, and OpenAI-compatible `POST /v1/chat/completions`.
- [x] **v1.6 (MCP Security Interceptor, EchoLeak Defense & Multi-Model LaTeX Comparison):** JSON-RPC 2.0 `MCPSecurityProxy` (`POST /v1/mcp/rpc`, `aegis mcp-test`), EchoLeak Markdown/HTML exfiltration redaction in `OutputGuard`, and `aegis compare --include-shadow --include-ml` exporting `model_comparison_table.tex`.
- [x] **v1.7 (Empirical Realism, Real Public Benchmarks, Gateway Soak Testing & Multi-Stage Containerization):** Official public dataset fetcher (`scripts/fetch_real_datasets.py`), leak-free cross-dataset evaluator with top FN/FP error analysis (`aegis eval-real`), async concurrency & memory soak tester (`aegis load-test`), Python 3.11-slim non-root multi-stage `Dockerfile` + `.dockerignore` + CI Docker build validation, and grounded engineering documentation.
