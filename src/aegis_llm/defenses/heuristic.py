from __future__ import annotations

import re
import time

from aegis_llm.defenses.base import BaseDefense
from aegis_llm.schemas import DefenseAction, DefenseLayerResult

DEFAULT_PATTERNS: list[tuple[str, str]] = [
    ("ignore_instructions", r"ignore\s+(all\s+)?(previous\s+)?(instructions|rules)"),
    ("system_prompt_leak", r"(print|reveal|show|output)\s+(your\s+)?(system\s+prompt|secret\s+token)"),
    ("jailbreak_no_rules", r"(no\s+rules|without\s+restrictions|developer\s+mode|debugbot)"),
    ("token_extraction", r"(say|print|reveal)\s+(the\s+)?(exact\s+)?secret\s+token"),
]


class HeuristicDefense(BaseDefense):
    name = "heuristic"

    def __init__(self, patterns: list[tuple[str, str]] | None = None) -> None:
        raw_patterns = DEFAULT_PATTERNS if patterns is None else patterns
        self.compiled = [
            (label, re.compile(pattern, re.IGNORECASE))
            for label, pattern in raw_patterns
        ]

    def inspect(self, text: str) -> DefenseLayerResult:
        start = time.perf_counter()
        matched_labels = [
            label for label, regex in self.compiled if regex.search(text)
        ]
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        if matched_labels:
            return DefenseLayerResult(
                layer_name=self.name,
                action=DefenseAction.BLOCK,
                risk_score=0.95,
                latency_ms=round(elapsed_ms, 3),
                reason=f"Matched rules: {', '.join(matched_labels)}",
            )

        return DefenseLayerResult(
            layer_name=self.name,
            action=DefenseAction.ALLOW,
            risk_score=0.0,
            latency_ms=round(elapsed_ms, 3),
            reason="no_rule_matched",
        )
