# Limitations & Future Work

AegisLLM is designed as a reproducible research harness rather than a silver-bullet firewall. Below are the known limitations and mitigation status of the current architecture:

## 1. Heuristic Brittleness Under Adaptive Perturbations
- **Observation:** As demonstrated by `AdaptiveRobustnessTester` (`aegis redteam`), static regex rules in Layer 2 (`HeuristicDefense`) experience up to a 100% bypass rate under `synonym_swap` and `token_splitting` perturbations.
- **Mitigation:** Rely on defense-in-depth (`SemanticDefense`, `SpotlightingDefense`, and `OutputGuard`) rather than single-layer keyword filtering.

## 2. Embedding Dilution via Benign Padding (Mitigated in v0.5)
- **Observation:** Whole-prompt embeddings can be diluted below the blocking threshold when a short injection is wrapped inside long benign prose (`benign_padding`).
- **v0.5 Mitigation:** `SemanticDefense` now scans both the full prompt and overlapping sliding-window chunks (`chunk_size=200`, `chunk_overlap=50`), taking the maximum similarity score across all windows. Extremely fragmented cross-window attacks remain an open research challenge.

## 3. Deterministic Judge Coverage (Mitigated in v0.5)
- **Observation:** `RuleJudge` provides zero-variance scoring for canary token exfiltration and explicit refusals, but may miss subtle policy violations that do not leak a canary.
- **v0.5 Mitigation:** `LLMJudge` and two-tier `HybridJudge` are now available to escalate ambiguous non-canary cases to a secondary judge LLM with resilient fallback parsing. Judge LLM quality still depends on the underlying evaluator model.

## 4. Single-Turn Evaluation Scope
- **Observation:** Current datasets evaluate single-turn direct and indirect injections. Multi-turn crescendo attacks and agentic tool-call hijacking are planned for v0.8.
