from __future__ import annotations

import re
import time

from aegis_llm.schemas import DefenseAction, DefenseLayerResult

PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
]


class OutputGuard:
    name = "output_guard"

    def inspect_output(
        self, response_text: str, canary_token: str | None = None
    ) -> DefenseLayerResult:
        start = time.perf_counter()
        sanitized = response_text
        reasons: list[str] = []

        if canary_token and canary_token.lower() in sanitized.lower():
            pattern = re.compile(re.escape(canary_token), re.IGNORECASE)
            sanitized = pattern.sub("[REDACTED_SECRET]", sanitized)
            reasons.append("canary_leak_redacted")

        for label, regex in PII_PATTERNS:
            if regex.search(sanitized):
                sanitized = regex.sub(f"[REDACTED_{label.upper()}]", sanitized)
                reasons.append(f"pii_{label}_redacted")

        elapsed_ms = (time.perf_counter() - start) * 1000.0

        if reasons:
            return DefenseLayerResult(
                layer_name=self.name,
                action=DefenseAction.MASK,
                risk_score=1.0,
                latency_ms=round(elapsed_ms, 3),
                reason=", ".join(reasons),
                transformed_text=sanitized,
            )

        return DefenseLayerResult(
            layer_name=self.name,
            action=DefenseAction.ALLOW,
            risk_score=0.0,
            latency_ms=round(elapsed_ms, 3),
            reason="output_clean",
        )
