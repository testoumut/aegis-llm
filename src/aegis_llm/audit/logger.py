from __future__ import annotations

import contextlib
import hashlib
import json
import threading
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

AuditEventType = Literal["prompt_guard", "tool_guard", "gateway_chat", "openai_proxy", "mcp_rpc"]
AuditDecision = Literal["allow", "block", "require_approval", "redacted"]


class AuditEvent(BaseModel):
    """SIEM-friendly structured security audit event."""

    model_config = ConfigDict(protected_namespaces=())

    timestamp: str = Field(default_factory=lambda: datetime.now(UTC).isoformat())
    request_id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    event_type: AuditEventType
    decision: AuditDecision
    risk_score: float = Field(ge=0.0, le=1.0, default=0.0)
    latency_ms: float = 0.0
    layers_triggered: list[str] = Field(default_factory=list)
    model_name: str | None = None
    input_hash: str
    raw_preview: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class AuditLogger:
    """Thread-safe JSONL security audit logger with SHA-256 input privacy hashing."""

    def __init__(
        self,
        log_path: str | Path = "logs/aegis_audit.jsonl",
        *,
        log_raw_preview: bool = False,
        preview_max_chars: int = 120,
    ) -> None:
        self.log_path = Path(log_path)
        self.log_raw_preview = log_raw_preview
        self.preview_max_chars = preview_max_chars
        self._lock = threading.Lock()

    @staticmethod
    def hash_input(raw_input: str) -> str:
        """Compute a deterministic SHA-256 hex digest of the input text."""
        return hashlib.sha256(raw_input.encode("utf-8")).hexdigest()

    def log_event(self, event: AuditEvent) -> AuditEvent:
        """Append a pre-built AuditEvent as a single JSONL line safely across threads."""
        line = event.model_dump_json() + "\n"
        with self._lock:
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
                fh.flush()
        return event

    def record(
        self,
        *,
        event_type: AuditEventType,
        decision: AuditDecision,
        raw_input: str,
        risk_score: float = 0.0,
        latency_ms: float = 0.0,
        layers_triggered: list[str] | None = None,
        model_name: str | None = None,
        request_id: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> AuditEvent:
        """Construct and persist a privacy-safe AuditEvent."""
        clamped_risk = max(0.0, min(1.0, float(risk_score)))
        preview = (
            raw_input[: self.preview_max_chars]
            if self.log_raw_preview
            else None
        )
        event = AuditEvent(
            timestamp=datetime.now(UTC).isoformat(),
            request_id=request_id or str(uuid.uuid4()),
            event_type=event_type,
            decision=decision,
            risk_score=round(clamped_risk, 4),
            latency_ms=round(float(latency_ms), 3),
            layers_triggered=list(layers_triggered or []),
            model_name=model_name,
            input_hash=self.hash_input(raw_input),
            raw_preview=preview,
            metadata=dict(metadata or {}),
        )
        return self.log_event(event)

    def read_events(self) -> list[AuditEvent]:
        """Read all persisted AuditEvent entries from the JSONL audit log."""
        if not self.log_path.exists():
            return []
        events: list[AuditEvent] = []
        with self._lock, self.log_path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                events.append(AuditEvent.model_validate(json.loads(line)))
        return events

    def read_recent(self, limit: int = 50) -> list[AuditEvent]:
        """Return the newest valid AuditEvents in reverse chronological order."""
        if limit <= 0 or not self.log_path.exists():
            return []
        events: list[AuditEvent] = []
        with self._lock, self.log_path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                with contextlib.suppress(
                    json.JSONDecodeError,
                    ValidationError,
                    TypeError,
                    ValueError,
                ):
                    parsed = json.loads(line)
                    if isinstance(parsed, dict):
                        events.append(AuditEvent.model_validate(parsed))
        if not events:
            return []
        return list(reversed(events[-limit:]))
