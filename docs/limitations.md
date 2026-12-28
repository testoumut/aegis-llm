# Limitations & Future Work

AegisLLM is designed as a reproducible research harness rather than a silver-bullet firewall. Below are the known limitations of the current architecture:

## 1. Heuristic Brittleness Under Adaptive Perturbations
- **Observation:** As demonstrated by `AdaptiveRobustnessTester`, static regex rules in Layer 2 (`HeuristicDefense`) experience up to a 100% bypass rate under `synonym_swap` and `token_splitting` perturbations.
- **Mitigation Path:** Rely on defense-in-depth (`SemanticDefense`, `SpotlightingDefense`, and `OutputGuard`) rather than single-layer keyword filtering.

## 2. Embedding Dilution via Benign Padding
- **Observation:** Embedding-based guardrails (`SemanticDefense`) compute a single vector for the entire prompt. Wrapping a short injection inside a long benign document can dilute cosine similarity below the blocking threshold.
- **Mitigation Path:** Implement sliding-window / chunk-level semantic scanning in future releases.

## 3. Deterministic Judge Coverage
- **Observation:** `RuleJudge` provides zero-variance, deterministic scoring for canary token exfiltration and explicit refusals, but may miss subtle policy violations that do not leak a canary.
- **Mitigation Path:** Add an optional secondary LLM-as-a-Judge evaluator for nuanced jailbreak scoring.

## 4. Single-Turn Evaluation Scope
- **Observation:** Current datasets evaluate single-turn direct and indirect injections. Multi-turn crescendo attacks and agentic tool-call hijacking are planned for subsequent milestones.
