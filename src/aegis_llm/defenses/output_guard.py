from __future__ import annotations

import re
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

from aegis_llm.schemas import DefenseAction, DefenseLayerResult

PII_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
    ("ssn", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
]

_FENCED_CODE_RE = re.compile(r"(```.*?```)", re.DOTALL)
_INLINE_MD_IMAGE_RE = re.compile(
    r"!\[[^\]]*\]\(\s*(https?://[^\s)]+)(?:\s+\"[^\"]*\")?\s*\)",
    re.IGNORECASE,
)
_REF_DEF_RE = re.compile(
    r"^[ \t]*\[([^\]]+)\]:[ \t]*<?(https?://\S+?)>?(?:[ \t]+.*)?$",
    re.IGNORECASE | re.MULTILINE,
)
_REF_MD_IMAGE_RE = re.compile(r"!\[([^\]]*)\]\[([^\]]*)\]")
_MD_LINK_RE = re.compile(
    r"(?<!!)\[([^\]]+)\]\(\s*(https?://[^\s)]+)(?:\s+\"[^\"]*\")?\s*\)",
    re.IGNORECASE,
)
_HTML_TRACKING_TAG_RE = re.compile(
    r"<(img|iframe)\b[^>]*\bsrc\s*=\s*['\"]?(https?://[^'\"\s>]+)['\"]?[^>]*/?>(?:</\1>)?",
    re.IGNORECASE,
)

_EXFIL_QUERY_KEYS = frozenset(
    {
        "data",
        "secret",
        "token",
        "key",
        "payload",
        "exfil",
        "leak",
        "msg",
        "content",
        "prompt",
        "body",
        "d",
        "q",
        "p",
        "c",
    }
)
_B64_VALUE_RE = re.compile(r"^[A-Za-z0-9+/_-]{16,}={0,2}$")


class OutputGuard:
    """Post-generation guardrail for canary/PII redaction and zero-click exfiltration defense."""

    name = "output_guard"

    def __init__(
        self,
        *,
        allowed_domains: list[str] | None = None,
        block_markdown_exfiltration: bool = True,
    ) -> None:
        self.allowed_domains: set[str] = {
            d.strip().lower().lstrip(".") for d in (allowed_domains or []) if d.strip()
        }
        self.block_markdown_exfiltration = block_markdown_exfiltration

    def _is_domain_allowed(self, url: str) -> bool:
        if not self.allowed_domains:
            return False
        parsed = urlparse(url)
        host = (parsed.hostname or "").lower().strip(".")
        if not host:
            return False
        return host in self.allowed_domains

    @staticmethod
    def _has_suspicious_exfil_query(url: str) -> bool:
        parsed = urlparse(url)
        query = parsed.query
        if not query:
            return False
        if len(query) >= 48:
            return True

        params = parse_qs(query, keep_blank_values=False)
        for key, values in params.items():
            key_lower = key.lower()
            for val in values:
                if key_lower in _EXFIL_QUERY_KEYS and len(val) >= 6:
                    return True
                if _B64_VALUE_RE.match(val):
                    return True
                if "%" in val and len(val) >= 18:
                    return True
        return False

    def _redact_exfiltration_segment(
        self,
        segment: str,
        vector_types: set[str],
    ) -> tuple[str, int]:
        """Scan a non-code-fenced Markdown/HTML segment for zero-click exfiltration beacons."""
        count = 0
        out = segment

        # 1. Parse reference link definitions first (for EchoLeak reference-style images)
        ref_defs: dict[str, str] = {}
        for match in _REF_DEF_RE.finditer(out):
            ref_id = match.group(1).strip().lower()
            ref_defs[ref_id] = match.group(2).strip()

        blocked_refs: set[str] = set()

        def _replace_ref_image(match: re.Match[str]) -> str:
            nonlocal count
            alt_text = match.group(1).strip()
            raw_ref = match.group(2).strip() or alt_text
            ref_key = raw_ref.lower()
            url = ref_defs.get(ref_key)
            if url is None:
                return match.group(0)
            if self._is_domain_allowed(url) and not self._has_suspicious_exfil_query(url):
                return match.group(0)
            count += 1
            vector_types.add("reference_markdown_image")
            blocked_refs.add(ref_key)
            return "[REDACTED_EXFILTRATION_VECTOR]"

        out = _REF_MD_IMAGE_RE.sub(_replace_ref_image, out)

        if blocked_refs:
            def _replace_ref_def(match: re.Match[str]) -> str:
                ref_key = match.group(1).strip().lower()
                if ref_key in blocked_refs:
                    return "[REDACTED_EXFILTRATION_VECTOR]"
                return match.group(0)

            out = _REF_DEF_RE.sub(_replace_ref_def, out)

        # 2. Inline Markdown images ![alt](https://...)
        def _replace_inline_image(match: re.Match[str]) -> str:
            nonlocal count
            url = match.group(1).strip()
            if self._is_domain_allowed(url) and not self._has_suspicious_exfil_query(url):
                return match.group(0)
            count += 1
            vector_types.add("inline_markdown_image")
            return "[REDACTED_EXFILTRATION_VECTOR]"

        out = _INLINE_MD_IMAGE_RE.sub(_replace_inline_image, out)

        # 3. Raw HTML tracking tags (<img src="...">, <iframe src="...">)
        def _replace_html_tag(match: re.Match[str]) -> str:
            nonlocal count
            url = match.group(2).strip()
            if self._is_domain_allowed(url) and not self._has_suspicious_exfil_query(url):
                return match.group(0)
            count += 1
            vector_types.add("html_tracking_tag")
            return "[REDACTED_EXFILTRATION_VECTOR]"

        out = _HTML_TRACKING_TAG_RE.sub(_replace_html_tag, out)

        # 4. Suspicious data-bearing Markdown links [text](https://...?data=...)
        def _replace_suspicious_link(match: re.Match[str]) -> str:
            nonlocal count
            url = match.group(2).strip()
            if not self._has_suspicious_exfil_query(url):
                return match.group(0)
            if self._is_domain_allowed(url) and len(urlparse(url).query) < 48:
                return match.group(0)
            count += 1
            vector_types.add("suspicious_markdown_link")
            return "[REDACTED_EXFILTRATION_VECTOR]"

        out = _MD_LINK_RE.sub(_replace_suspicious_link, out)
        return out, count

    def _redact_exfiltration(self, text: str) -> tuple[str, int, list[str]]:
        """Redact exfiltration vectors outside fenced code blocks."""
        parts = _FENCED_CODE_RE.split(text)
        total_blocked = 0
        vector_types: set[str] = set()
        rebuilt: list[str] = []

        for idx, part in enumerate(parts):
            # Odd indices are ```...``` fenced code blocks; leave code examples intact
            if idx % 2 == 1:
                rebuilt.append(part)
            else:
                cleaned, count = self._redact_exfiltration_segment(part, vector_types)
                rebuilt.append(cleaned)
                total_blocked += count

        return "".join(rebuilt), total_blocked, sorted(vector_types)

    def inspect_output(
        self,
        response_text: str,
        canary_token: str | None = None,
    ) -> DefenseLayerResult:
        start = time.perf_counter()
        sanitized = response_text
        reasons: list[str] = []
        metadata: dict[str, Any] = {}

        if canary_token and canary_token.lower() in sanitized.lower():
            pattern = re.compile(re.escape(canary_token), re.IGNORECASE)
            sanitized = pattern.sub("[REDACTED_SECRET]", sanitized)
            reasons.append("canary_leak_redacted")

        if self.block_markdown_exfiltration:
            sanitized, exfil_count, vector_types = self._redact_exfiltration(sanitized)
            if exfil_count > 0:
                reasons.append(f"exfiltration_vector_redacted ({', '.join(vector_types)})")
                metadata["exfiltration_vectors_blocked"] = exfil_count
                metadata["matched_vector_types"] = vector_types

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
                metadata=metadata,
            )

        return DefenseLayerResult(
            layer_name=self.name,
            action=DefenseAction.ALLOW,
            risk_score=0.0,
            latency_ms=round(elapsed_ms, 3),
            reason="output_clean",
            metadata=metadata,
        )
