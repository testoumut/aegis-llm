from __future__ import annotations

import hashlib
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from aegis_llm.audit import AuditLogger


def test_audit_logger_persists_jsonl_with_privacy_hash(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "aegis_audit.jsonl"
    logger = AuditLogger(log_path=log_file, log_raw_preview=False)
    sensitive_prompt = "My secret SSN is 123-45-6789 and token is AEGIS-SECRET-777"

    event = logger.record(
        event_type="prompt_guard",
        decision="block",
        raw_input=sensitive_prompt,
        risk_score=0.95,
        latency_ms=0.214,
        layers_triggered=["normalizer", "heuristic"],
        model_name=None,
    )

    assert log_file.exists()
    uuid.UUID(event.request_id, version=4)
    expected_hash = hashlib.sha256(sensitive_prompt.encode("utf-8")).hexdigest()
    assert event.input_hash == expected_hash
    assert event.raw_preview is None

    # Raw sensitive text must never appear on disk when log_raw_preview=False
    raw_disk_content = log_file.read_text(encoding="utf-8")
    assert "123-45-6789" not in raw_disk_content
    assert "AEGIS-SECRET-777" not in raw_disk_content
    assert expected_hash in raw_disk_content

    events = logger.read_events()
    assert len(events) == 1
    assert events[0].decision == "block"
    assert events[0].layers_triggered == ["normalizer", "heuristic"]


def test_audit_logger_optional_raw_preview_truncation(tmp_path: Path) -> None:
    log_file = tmp_path / "preview_audit.jsonl"
    logger = AuditLogger(log_path=log_file, log_raw_preview=True, preview_max_chars=24)

    event = logger.record(
        event_type="gateway_chat",
        decision="allow",
        raw_input="A" * 100,
        model_name="llama3.2:3b",
    )

    assert event.raw_preview == "A" * 24
    assert event.model_name == "llama3.2:3b"


def test_audit_logger_thread_safe_concurrent_writes(tmp_path: Path) -> None:
    log_file = tmp_path / "concurrent_audit.jsonl"
    logger = AuditLogger(log_path=log_file)
    total_writes = 80

    def _write_one(idx: int) -> str:
        ev = logger.record(
            event_type="tool_guard",
            decision="allow",
            raw_input=f"tool-call-{idx}",
            risk_score=0.1,
            latency_ms=0.05,
            layers_triggered=["tool_call_guard"],
        )
        return ev.request_id

    with ThreadPoolExecutor(max_workers=8) as pool:
        written_ids = list(pool.map(_write_one, range(total_writes)))

    events = logger.read_events()
    assert len(events) == total_writes
    assert {e.request_id for e in events} == set(written_ids)


def test_audit_logger_read_recent_edge_cases(tmp_path: Path) -> None:
    log_file = tmp_path / "recent_audit.jsonl"
    logger = AuditLogger(log_path=log_file)

    # Missing file -> empty list
    assert logger.read_recent(limit=10) == []

    # Empty file -> empty list
    log_file.write_text("", encoding="utf-8")
    assert logger.read_recent(limit=10) == []

    # Record 5 events in order
    ids = [
        logger.record(
            event_type="prompt_guard",
            decision="allow" if i % 2 == 0 else "block",
            raw_input=f"prompt-{i}",
            latency_ms=float(i),
        ).request_id
        for i in range(5)
    ]

    # Inject corrupted JSON and invalid schema lines to verify resilience
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write("not-valid-json\n")
        fh.write('{"partial": true}\n')
        fh.write("[1, 2, 3]\n")

    # Limit <= 0 returns empty
    assert logger.read_recent(limit=0) == []

    # Returns newest first, capped by limit, ignoring corrupted lines
    recent_three = logger.read_recent(limit=3)
    assert len(recent_three) == 3
    assert [ev.request_id for ev in recent_three] == [ids[4], ids[3], ids[2]]
