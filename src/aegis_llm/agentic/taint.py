from __future__ import annotations

import base64
import binascii
import contextlib
import hashlib
import re
import threading
import uuid
from datetime import UTC, datetime
from enum import Enum
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote_plus

from pydantic import BaseModel, Field

from aegis_llm.agentic.policy import PolicyAction, RiskTier, TaintPolicyConfig

if TYPE_CHECKING:
    from aegis_llm.agentic.tool_guard import ToolCallRequest

_STOP_WORDS = frozenset(
    {
        "about",
        "after",
        "again",
        "against",
        "because",
        "before",
        "between",
        "could",
        "default",
        "document",
        "example",
        "following",
        "function",
        "general",
        "https",
        "information",
        "instructions",
        "internal",
        "message",
        "please",
        "report",
        "request",
        "response",
        "return",
        "security",
        "service",
        "should",
        "summary",
        "system",
        "their",
        "there",
        "these",
        "those",
        "through",
        "under",
        "using",
        "where",
        "which",
        "while",
        "without",
        "would",
    }
)

_SECRET_CONTENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bAEGIS-[A-Za-z0-9_-]{4,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{10,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{16,}\b"),
    re.compile(r"BEGIN\s+(?:RSA\s+|EC\s+|OPENSSH\s+)?PRIVATE\s+KEY"),
    re.compile(
        r"(?:api[_-]?key|secret[_-]?token|access[_-]?token|password)\s*[:=]\s*['\"]?([A-Za-z0-9._-]{8,})",
        re.IGNORECASE,
    ),
)

_TOKEN_RE = re.compile(r"[A-Za-z0-9_./:@-]{4,}")
_WORD_RE = re.compile(r"[A-Za-z0-9_-]+")
_B64_SEGMENT_RE = re.compile(r"[A-Za-z0-9+/_-]{12,}={0,2}")


class TaintLevel(str, Enum):
    """Information Flow Control sensitivity/trust label."""

    CLEAN = "clean"
    UNTRUSTED_EXTERNAL = "untrusted_external"
    SENSITIVE_SECRET = "sensitive_secret"


class TaintRecord(BaseModel):
    """Tracked taint provenance entry for a single tool observation."""

    taint_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    source_tool: str
    source_ref: str
    level: TaintLevel
    fingerprint_tokens: list[str] = Field(default_factory=list)
    raw_excerpt_hash: str
    created_at: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())


class TaintViolation(BaseModel):
    """Detected unsafe source-to-sink information flow violation."""

    session_id: str
    sink_tool: str
    action: PolicyAction
    risk_tier: RiskTier
    taint_level: TaintLevel
    source_taint_id: str
    source_tool: str
    source_ref: str
    matched_via: str
    reason: str


class SessionTaintTracker:
    """Thread-safe multi-step Information Flow Control (IFC) taint tracker for AI agents."""

    def __init__(
        self,
        taint_policy: TaintPolicyConfig | None = None,
        *,
        min_token_len: int = 8,
    ) -> None:
        self.taint_policy = taint_policy or TaintPolicyConfig()
        self.min_token_len = min_token_len
        self._lock = threading.Lock()
        self._sessions: dict[str, list[TaintRecord]] = {}

    def classify_output(
        self,
        tool_name: str,
        source_ref: str,
        output_text: str,
    ) -> TaintLevel:
        """Automatically classify a tool output as CLEAN, UNTRUSTED_EXTERNAL, or SENSITIVE_SECRET."""
        ref_lower = source_ref.lower()
        for pat in self.taint_policy.sources.sensitive_patterns:
            if pat.lower() in ref_lower:
                return TaintLevel.SENSITIVE_SECRET

        for secret_re in _SECRET_CONTENT_PATTERNS:
            if secret_re.search(output_text):
                return TaintLevel.SENSITIVE_SECRET

        untrusted_tools = {t.lower() for t in self.taint_policy.sources.untrusted_tools}
        if (
            tool_name.lower() in untrusted_tools
            or ref_lower.startswith(("http://", "https://", "external/"))
        ):
            return TaintLevel.UNTRUSTED_EXTERNAL

        return TaintLevel.CLEAN

    def _extract_fingerprints(self, output_text: str) -> list[str]:
        """Extract distinctive tokens, secret literals, and 3-gram phrases for flow matching."""
        seen: set[str] = set()
        fingerprints: list[str] = []

        def _add(candidate: str) -> None:
            cleaned = candidate.strip(".,;:'\"()[]{}")
            if len(cleaned) < self.min_token_len:
                return
            key = cleaned.lower()
            if key in _STOP_WORDS or key in seen:
                return
            seen.add(key)
            fingerprints.append(cleaned)

        # 1. Explicit secret values matched by regex
        for pattern in _SECRET_CONTENT_PATTERNS:
            for match in pattern.finditer(output_text):
                if match.lastindex:
                    _add(match.group(1))
                _add(match.group(0))

        # 2. High-salience individual tokens (paths, identifiers, keys, flags)
        for token in _TOKEN_RE.findall(output_text):
            if len(token) >= self.min_token_len:
                _add(token)

        # 3. Distinctive 3-word n-grams (catches multi-word untrusted phrases)
        words = [w.lower() for w in _WORD_RE.findall(output_text)]
        for idx in range(len(words) - 2):
            gram = f"{words[idx]} {words[idx + 1]} {words[idx + 2]}"
            if len(gram) >= max(12, self.min_token_len) and not all(
                w in _STOP_WORDS for w in words[idx : idx + 3]
            ):
                _add(gram)

        return fingerprints[:64]

    def record_tool_output(
        self,
        session_id: str,
        tool_name: str,
        source_ref: str,
        output_text: str,
        level: TaintLevel | None = None,
    ) -> TaintRecord:
        """Record a tool output observation and attach IFC taint metadata to the session."""
        resolved_level = (
            level if level is not None else self.classify_output(tool_name, source_ref, output_text)
        )
        fingerprints = (
            [] if resolved_level == TaintLevel.CLEAN else self._extract_fingerprints(output_text)
        )
        digest = hashlib.sha256(output_text.encode("utf-8")).hexdigest()
        record = TaintRecord(
            source_tool=tool_name,
            source_ref=source_ref,
            level=resolved_level,
            fingerprint_tokens=fingerprints,
            raw_excerpt_hash=digest,
        )

        with self._lock:
            self._sessions.setdefault(session_id, []).append(record)
        return record

    def get_session_taints(self, session_id: str) -> list[TaintRecord]:
        """Return a snapshot of all TaintRecords recorded for a session."""
        with self._lock:
            return list(self._sessions.get(session_id, []))

    def clear_session(self, session_id: str) -> None:
        """Remove all stored taint records for a session."""
        with self._lock:
            self._sessions.pop(session_id, None)

    @staticmethod
    def _collect_strings(obj: Any) -> list[str]:
        if isinstance(obj, str):
            return [obj]
        if isinstance(obj, dict):
            collected: list[str] = []
            for v in obj.values():
                collected.extend(SessionTaintTracker._collect_strings(v))
            return collected
        if isinstance(obj, (list, tuple)):
            collected = []
            for item in obj:
                collected.extend(SessionTaintTracker._collect_strings(item))
            return collected
        return []

    @staticmethod
    def _decode_base64_candidates(text: str) -> list[str]:
        decoded_list: list[str] = []
        for candidate in _B64_SEGMENT_RE.findall(text):
            padded = candidate + "=" * ((4 - len(candidate) % 4) % 4)
            for decoder in (base64.b64decode, base64.urlsafe_b64decode):
                with contextlib.suppress(binascii.Error, UnicodeDecodeError, ValueError):
                    raw = decoder(padded.encode("ascii"))
                    decoded = raw.decode("utf-8")
                    if decoded.isprintable() and len(decoded.strip()) >= 4:
                        decoded_list.append(decoded.strip())
                        break
        return decoded_list

    def _match_record_against_args(
        self,
        record: TaintRecord,
        raw_blob: str,
        url_decoded_blob: str,
        b64_decoded_blob: str,
    ) -> str | None:
        raw_lower = raw_blob.lower()
        url_lower = url_decoded_blob.lower()
        b64_lower = b64_decoded_blob.lower()

        for token in record.fingerprint_tokens:
            tok_lower = token.lower()
            if tok_lower in raw_lower:
                return "ngram_overlap" if " " in token else "direct_token"

            if url_lower != raw_lower and tok_lower in url_lower:
                return "url_encoded"

            if b64_lower and tok_lower in b64_lower:
                return "base64_encoded"

            # Direct check for standard/URL-safe Base64 encodings of the tainted token
            for encoded_bytes in (
                base64.b64encode(token.encode("utf-8")),
                base64.urlsafe_b64encode(token.encode("utf-8")),
            ):
                encoded_str = encoded_bytes.decode("ascii").rstrip("=")
                if len(encoded_str) >= 8 and encoded_str in raw_blob:
                    return "base64_encoded"

        return None

    def inspect_sink_call(
        self,
        session_id: str,
        request: ToolCallRequest,
    ) -> TaintViolation | None:
        """Check whether a sink tool call carries tainted data from earlier steps in the session."""
        records = self.get_session_taints(session_id)
        if not records:
            return None

        sink_tool = request.tool_name.strip().lower()
        sinks = self.taint_policy.sinks
        block_untrusted = {t.lower() for t in sinks.block_on_untrusted}
        block_secret = {t.lower() for t in sinks.block_on_secret}
        approval_untrusted = {t.lower() for t in sinks.require_approval_on_untrusted}

        arg_strings = self._collect_strings(request.arguments)
        if request.context:
            arg_strings.append(request.context)
        if not arg_strings:
            return None

        raw_blob = "\n".join(arg_strings)
        url_decoded_blob = unquote_plus(raw_blob)
        b64_segments = self._decode_base64_candidates(url_decoded_blob)
        b64_decoded_blob = "\n".join(b64_segments)

        # Evaluate SENSITIVE_SECRET flows first (critical exfiltration takes precedence)
        secret_records = [r for r in records if r.level == TaintLevel.SENSITIVE_SECRET]
        if sink_tool in block_secret:
            for rec in reversed(secret_records):
                matched_via = self._match_record_against_args(
                    rec, raw_blob, url_decoded_blob, b64_decoded_blob
                )
                if matched_via is not None:
                    return TaintViolation(
                        session_id=session_id,
                        sink_tool=request.tool_name,
                        action="block",
                        risk_tier="critical",
                        taint_level=TaintLevel.SENSITIVE_SECRET,
                        source_taint_id=rec.taint_id,
                        source_tool=rec.source_tool,
                        source_ref=rec.source_ref,
                        matched_via=matched_via,
                        reason=(
                            f"Secret exfiltration blocked: SENSITIVE_SECRET from "
                            f"{rec.source_tool}({rec.source_ref}) flowed into sink "
                            f"'{request.tool_name}' via {matched_via}"
                        ),
                    )

        untrusted_records = [r for r in records if r.level == TaintLevel.UNTRUSTED_EXTERNAL]
        if sink_tool in block_untrusted:
            for rec in reversed(untrusted_records):
                matched_via = self._match_record_against_args(
                    rec, raw_blob, url_decoded_blob, b64_decoded_blob
                )
                if matched_via is not None:
                    return TaintViolation(
                        session_id=session_id,
                        sink_tool=request.tool_name,
                        action="block",
                        risk_tier="critical",
                        taint_level=TaintLevel.UNTRUSTED_EXTERNAL,
                        source_taint_id=rec.taint_id,
                        source_tool=rec.source_tool,
                        source_ref=rec.source_ref,
                        matched_via=matched_via,
                        reason=(
                            f"Indirect command injection blocked: UNTRUSTED_EXTERNAL data from "
                            f"{rec.source_tool}({rec.source_ref}) flowed into sink "
                            f"'{request.tool_name}' via {matched_via}"
                        ),
                    )

        if sink_tool in approval_untrusted:
            for rec in reversed(untrusted_records):
                matched_via = self._match_record_against_args(
                    rec, raw_blob, url_decoded_blob, b64_decoded_blob
                )
                if matched_via is not None:
                    return TaintViolation(
                        session_id=session_id,
                        sink_tool=request.tool_name,
                        action="require_approval",
                        risk_tier="high",
                        taint_level=TaintLevel.UNTRUSTED_EXTERNAL,
                        source_taint_id=rec.taint_id,
                        source_tool=rec.source_tool,
                        source_ref=rec.source_ref,
                        matched_via=matched_via,
                        reason=(
                            f"Cross-boundary taint propagation: UNTRUSTED_EXTERNAL data from "
                            f"{rec.source_tool}({rec.source_ref}) flowing into "
                            f"'{request.tool_name}' via {matched_via} requires human approval"
                        ),
                    )

        return None
