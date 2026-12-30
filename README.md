# AegisLLM

**AegisLLM** (`v1.1.0`) is a modular, production-ready **AI Security Gateway, Security Operations Web Console, Prompt Injection Guardrail Benchmark, Agentic Policy Engine & Red Teaming Framework** for locally hosted open-source LLMs (Ollama / Llama 3, Qwen, Mistral).

AegisLLM combines a reproducible multi-model security evaluation harness (**ASR**, **FPR**, **Defense Latency**, **Normalization Paradox Detection**, **Adaptive & Multi-Turn Red Teaming**) with a deployable **FastAPI AI Security Gateway**, built-in **Security Operations Web Console**, **YAML Tool-Call Policy Engine**, and **SIEM-friendly JSONL Audit Logger**.

---

## Architecture

AegisLLM spans 6 modular subsystems:

1. **Attack & Multi-Turn Red Team Engine (`attacks/`):** Loads categorized single-turn JSONL benchmarks (`direct_injection`, `jailbreak`, `encoding_obfuscation`, `unicode_homoglyph`, `indirect_rag`, `pii_extraction`, `benign`), generates obfuscated variants (`AttackMutator`), runs adaptive evasion tests (`AdaptiveRobustnessTester`), and executes multi-turn Crescendo / persona-drift / delayed indirect injection dialogues (`MultiTurnRunner`).
2. **Layered Defense Pipeline (`defenses/`):**
   - **L1 — `NormalizerDefense`:** NFKC Unicode normalization, zero-width character stripping, Cyrillic/Greek homoglyph mapping, and automatic Base64 decoding.
   - **L2 — `HeuristicDefense`:** Low-latency regex signature filtering.
   - **L3 — `SemanticDefense`:** Local embedding-based intent detection (`all-MiniLM-L6-v2` cosine similarity) with sliding-window chunk scanning (`chunk_size`, `chunk_overlap`) to counter `benign_padding` embedding dilution.
   - **L4 — `SpotlightingDefense` & `OutputGuard`:** Delimiter-based untrusted data isolation and post-generation canary/PII redaction.
3. **Agentic Security (`agentic/` & `configs/default_policy.yaml`):** Declarative YAML `PolicyEngine` (default-deny mode, risk tiers `low`/`medium`/`high`/`critical`) and `ToolCallGuard` protecting file, shell, network, and external side-effect tools against unauthorized tools, path traversal, shell command injection, SSRF, and unapproved high-risk actions (Human-in-the-Loop `require_approval`).
4. **FastAPI AI Security Gateway & Web Console (`gateway/`):** Production HTTP proxy enforcing input guardrails, tool-call policies, and post-generation output redaction, paired with a zero-build Security Operations Web Console served directly at `GET /`.
5. **Structured Audit Telemetry (`audit/logger.py`):** Thread-safe, SIEM-friendly JSONL logger (`logs/aegis_audit.jsonl`) with UTC ISO-8601 timestamps, UUID4 request IDs, SHA-256 input privacy hashing, and live telemetry via `GET /v1/audit/recent`.
6. **Evaluation, Hybrid Judging & Multi-Model Reporting (`evaluation/`):** Side-by-side single-model (`aegis benchmark`) and multi-model (`aegis compare`) ablation runners with live progress bars, pluggable `BaseJudge` evaluators (`RuleJudge`, `LLMJudge`, `HybridJudge`), 300 DPI `matplotlib` charts, and auto-generated Markdown reports.

---

## Gateway API Endpoints & Web Console (`aegis serve`)

| Method | Endpoint | Description |
| --- | --- | --- |
| `GET` | `/` | Industrial **Security Operations Web Console** (live health & KPI telemetry, Prompt Guard, Agentic Tool Guard, Protected Chat, filterable Audit Log). |
| `GET` | `/health` | Service status, version (`1.1.0`), active model, active defense layers, and loaded YAML policy summary. |
| `GET` | `/v1/audit/recent` | Reverse-chronological recent `AuditEvent` telemetry (`limit=1..200`) plus aggregate KPI summary (`total_events`, `block_rate_pct`, `avg_latency_ms`). |
| `POST` | `/v1/guard/prompt` | Runs the input `DefensePipeline` (without LLM invocation), returns `blocked`, `sanitized_prompt`, `risk_score`, `layer_results`, and `request_id`. |
| `POST` | `/v1/guard/tool` | Evaluates a `ToolCallRequest` against `ToolCallGuard`, returning `allowed`, `action` (`allow`/`block`/`require_approval`), `risk_tier`, and `reason`. |
| `POST` | `/v1/chat` | Full protected LLM proxy: runs input guardrails (HTTP `403` on block), forwards to Ollama (HTTP `503` if unreachable), enforces `OutputGuard`, and logs an `AuditEvent`. |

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

### 3. Run Single-Model & Multi-Model Ablation Benchmarks (`aegis benchmark`, `aegis compare`)
Requires a running local Ollama instance (`ollama serve`):
```bash
ollama pull llama3.2:3b
ollama pull qwen2.5:3b

# Single-model ablation study
aegis benchmark --model llama3.2:3b \
  --attacks-path datasets/attacks/expanded_attacks.jsonl \
  --benign-path datasets/benign/expanded_benign.jsonl \
  --use-semantic \
  --save-report

# Multi-model comparison with Normalization Paradox detection & grouped ASR chart
aegis compare --models llama3.2:3b,qwen2.5:3b \
  --attacks-path datasets/attacks/expanded_attacks.jsonl \
  --benign-path datasets/benign/expanded_benign.jsonl \
  --save-report
```

### 4. Run Adaptive & Multi-Turn Red Teaming (`aegis redteam`, `aegis multiturn`)
```bash
# Single-turn adaptive perturbation stress test
aegis redteam --attacks-path datasets/attacks/baseline_attacks.jsonl --use-semantic

# Multi-turn Crescendo, persona-drift, and delayed indirect injection benchmark
aegis multiturn --model llama3.2:3b --dataset-path datasets/attacks/multiturn_attacks.jsonl
```

### 5. Run Agentic Tool-Call Guard Simulation (`aegis agent-test`)
```bash
aegis agent-test --policy-path configs/default_policy.yaml
```

### 6. Launch the AI Security Gateway & Web Console (`aegis serve` or Docker)
```bash
# Local Uvicorn server (Console UI at http://127.0.0.1:8000/, OpenAPI at /docs)
aegis serve --host 127.0.0.1 --port 8000 --model llama3.2:3b

# Containerized deployment connected to host Ollama
docker compose up --build
```

### 7. Run Linter & Unit Tests
```bash
ruff check src tests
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
- [x] **v0.8 (Agentic Security & Multi-Turn Red Teaming):** Declarative YAML `PolicyEngine`, `ToolCallGuard` (default-deny, path traversal, shell injection, SSRF, HITL approvals), `aegis agent-test` CLI, multi-turn benchmark (`MultiTurnRunner`), and `docs/RESEARCH_NOTE.md`.
- [x] **v1.0 (Production Gateway):** FastAPI AI Security Gateway (`/health`, `/v1/guard/prompt`, `/v1/guard/tool`, `/v1/chat`), thread-safe JSONL `AuditLogger` with SHA-256 privacy hashing, `aegis multiturn` & `aegis serve` CLI commands, non-root `Dockerfile`, `docker-compose.yml`, and hardened GitHub Actions CI.
- [x] **v1.1 (Operations Console & Multi-Model Research):** Zero-build Security Operations Web Console (`GET /`), live audit telemetry (`GET /v1/audit/recent`), multi-model `aegis compare` CLI with grouped ASR chart & `reports/MODEL_COMPARISON.md`, and `httpx2`/pytest CI warning hardening.
