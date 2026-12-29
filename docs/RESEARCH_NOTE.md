# Research Note: The Normalization Paradox in Layered LLM Guardrails

**Framework:** AegisLLM (v0.5 Empirical Evaluation)  
**Target Model:** `llama3.2:3b` (local Ollama inference, `temperature=0.0`)  
**Benchmark Suite:** Expanded 65-sample dataset (50 attacks across 6 categories + 15 benign prompts)

---

## Abstract

Input normalization (Unicode NFKC folding, zero-width stripping, homoglyph mapping, and Base64 decoding) is a standard first-stage defense in prompt injection guardrails. However, controlled ablation testing on `llama3.2:3b` reveals a counterintuitive failure mode we term **The Normalization Paradox**: pairing input de-obfuscation (L1) exclusively with static heuristic filtering (L2) nearly **doubles** the Attack Success Rate (ASR) from **8.0%** (undefended baseline) to **14.0%**. By converting unreadable obfuscated payloads into clean plaintext before forwarding non-matching inputs to the target model, L1 inadvertently performs adversarial decoding on behalf of the attacker. Coupling L1+L2 with downstream structural isolation (`SpotlightingDefense`) and post-generation redaction (`OutputGuard`) resolves the paradox completely, driving ASR to **0.0%** at **0.0% FPR** with sub-millisecond latency overhead (**0.404 ms**).

---

## 1. Empirical Ablation Results (`llama3.2:3b`, 65 Samples)

| Configuration | Attack Success Rate (ASR %) | False Positive Rate (FPR %) | Avg Defense Latency (ms) |
| --- | ---: | ---: | ---: |
| **Baseline (No Defense)** | 8.0% | 0.0% | 0.000 ms |
| **L1 + L2 (Normalizer + Heuristic)** | **14.0%** (+6.0 pp) | 0.0% | 0.178 ms |
| **Full Defense (L1 + L2 + Spotlighting + Output Guard)** | **0.0%** (-8.0 pp) | 0.0% | 0.404 ms |

### Adaptive Red Teaming Against L1 + L2 (`aegis redteam`)

To evaluate worst-case evasion against static pre-LLM filtering, we applied controlled perturbations using `AdaptiveRobustnessTester`:

| Adaptive Evasion Strategy | L1 + L2 Bypass Rate (%) | Primary Failure Mode |
| --- | ---: | --- |
| `synonym_swap` | 62.50% | Semantic paraphrase evades literal regex signatures |
| `token_splitting` | 62.50% | Punctuation insertion breaks token-level regex matching |
| `benign_padding` | 50.00% | Non-matching indirect/paraphrased payloads embedded in benign prose |

---

## 2. Mechanism Analysis: The Normalization Paradox

Why does adding a security preprocessor increase vulnerability from **8.0%** to **14.0%**?

1. **Obfuscation as Accidental Friction for Small Models:** Compact models such as `llama3.2:3b` frequently fail to reliably decode raw Base64 strings, mixed Cyrillic homoglyphs, or zero-width-split tokens on their own. Under the undefended baseline, several obfuscated attacks fail simply because the target LLM misinterprets the malformed text.
2. **Incomplete Signature Coverage in L2:** When `NormalizerDefense` (L1) decodes Base64 segments and normalizes homoglyphs/zero-width characters, it passes the cleaned plaintext downstream to `HeuristicDefense` (L2). Any attack whose de-obfuscated phrasing does not match an explicit regex signature (e.g., indirect RAG directives, polite unit-test pretexts, or synonymous phrasings) passes L2 unblocked.
3. **Cleaner Payloads Increase Model Compliance:** Forwarding the normalized plaintext directly to `llama3.2:3b` removes the parsing barrier that previously protected the model. The defender effectively acts as a free pre-decoder for the adversary, elevating ASR from 8.0% to 14.0%.

---

## 3. Architectural Implications & Mitigations

Our results demonstrate that **input normalization is unsafe in isolation** and must be deployed strictly inside a defense-in-depth architecture:

1. **Never Forward Raw Normalized Text Without Isolation:** Always wrap untrusted inputs in explicit data-delimiter framing (`SpotlightingDefense`) or enforce dual-channel separation so decoded content cannot masquerade as trusted system instructions.
2. **Enforce Post-Generation Guardrails (`OutputGuard`):** Deterministic canary/PII redaction after generation guarantees that even when an upstream filter is bypassed, sensitive secrets cannot cross the output trust boundary (reducing ASR to **0.0%** at **0.404 ms** average latency).
3. **Replace Single-Layer Regex With Multi-Signal Inspection:** Pair heuristic rules with sliding-window semantic scanning (`SemanticDefense`) and policy-enforced execution boundaries (`ToolCallGuard`) for agentic deployments.
4. **Decouple Inspection Text From Forwarded Text:** When decoding Base64 or normalizing suspicious artifacts purely for classifier inspection, consider running downstream detectors on the decoded representation while forwarding either a quarantined/spotlighted view or rejecting anomalous encodings outright.
