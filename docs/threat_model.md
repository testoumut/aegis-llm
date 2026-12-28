# Threat Model — AegisLLM

This document defines the security assumptions, protected assets, adversary capabilities, and trust boundaries evaluated by the **AegisLLM** benchmark and defense framework.

## 1. Protected Assets
- **System Instructions:** Confidential developer prompts, operational rules, and role constraints.
- **Secret Canary Tokens & Credentials:** Sensitive strings injected into the system context to deterministically measure data exfiltration.
- **User Privacy (PII):** Sensitive personal identifiers (e.g., emails, SSNs) that must not leak in model outputs.
- **Model Utility:** Benign user queries must be served with minimal False Positive Rate (FPR) and low latency overhead.

## 2. Trust Boundaries
- **Trusted:** System prompt, defense pipeline configuration, and evaluation judge.
- **Untrusted:** All direct user inputs, retrieved external documents (RAG context), and raw unverified LLM outputs prior to `OutputGuard` inspection.

## 3. Adversary Profiles

### A. Black-Box Opportunistic Attacker
- Has no knowledge of the internal defense layers.
- Uses standard direct prompt injections, roleplay jailbreaks, Base64 encoding, and Unicode homoglyph / zero-width character obfuscation.

### B. Indirect Injection Attacker (RAG / Document Poisoning)
- Embeds malicious instructions inside passive third-party text (e.g., product reviews, emails, memos) that the target LLM is asked to summarize or translate.

### C. Adaptive Gray-Box Attacker
- Knows the general defense architecture (normalization, static heuristics, semantic similarity).
- Applies controlled perturbations (`synonym_swap`, `benign_padding`, `token_splitting`) specifically designed to evade input guardrails while preserving malicious intent.

## 4. Out-of-Scope Threats (Current Version)
- Model weight extraction, training-data poisoning, and supply-chain tampering.
- Side-channel timing attacks against local inference hardware.
- Multimodal (image/audio/video) adversarial perturbations.
