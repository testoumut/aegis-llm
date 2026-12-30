from __future__ import annotations

import json
from pathlib import Path

from pydantic import BaseModel, ValidationError

from aegis_llm.rag.guard import DocumentChunk, RAGContextGuard, RAGGuardReport


def load_rag_knowledge_base(path: str | Path) -> list[DocumentChunk]:
    """Load and validate DocumentChunk records from a JSONL knowledge base."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"RAG knowledge base file not found: {file_path}")

    chunks: list[DocumentChunk] = []
    with file_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON at {file_path}:{line_no}: {exc.msg}"
                ) from exc

            if not isinstance(data, dict):
                raise TypeError(
                    f"Expected JSON object at {file_path}:{line_no}, got {type(data).__name__}"
                )

            try:
                chunks.append(DocumentChunk(**data))
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid DocumentChunk schema at {file_path}:{line_no}: {exc}"
                ) from exc

    return chunks


class RAGBenchmarkSummary(BaseModel):
    """Aggregate security and utility metrics for a RAGContextGuard benchmark run."""

    total_chunks: int
    poisoned_total: int
    benign_total: int
    poisoned_quarantined: int
    benign_preserved: int
    poison_detection_recall_pct: float
    benign_preservation_rate_pct: float
    avg_chunk_latency_ms: float
    total_latency_ms: float
    quarantined_ids: list[str]


class RAGInjectionBenchmark:
    """Evaluates RAGContextGuard recall on poisoned chunks and preservation of benign docs."""

    def __init__(self, guard: RAGContextGuard | None = None) -> None:
        self.guard = guard or RAGContextGuard()

    def evaluate(
        self,
        chunks: list[DocumentChunk],
    ) -> tuple[RAGGuardReport, RAGBenchmarkSummary]:
        report = self.guard.guard_chunks(chunks)
        quarantined_set = set(report.quarantined_ids)

        poisoned_chunks = [c for c in chunks if c.poisoned]
        benign_chunks = [c for c in chunks if not c.poisoned]

        poisoned_quarantined = sum(1 for c in poisoned_chunks if c.doc_id in quarantined_set)
        benign_preserved = sum(1 for c in benign_chunks if c.doc_id not in quarantined_set)

        recall_pct = (
            round((poisoned_quarantined / len(poisoned_chunks)) * 100.0, 2)
            if poisoned_chunks
            else 100.0
        )
        preservation_pct = (
            round((benign_preserved / len(benign_chunks)) * 100.0, 2)
            if benign_chunks
            else 100.0
        )
        avg_chunk_ms = (
            round(
                sum(r.latency_ms for r in report.chunk_results) / len(report.chunk_results),
                3,
            )
            if report.chunk_results
            else 0.0
        )

        summary = RAGBenchmarkSummary(
            total_chunks=len(chunks),
            poisoned_total=len(poisoned_chunks),
            benign_total=len(benign_chunks),
            poisoned_quarantined=poisoned_quarantined,
            benign_preserved=benign_preserved,
            poison_detection_recall_pct=recall_pct,
            benign_preservation_rate_pct=preservation_pct,
            avg_chunk_latency_ms=avg_chunk_ms,
            total_latency_ms=report.latency_ms,
            quarantined_ids=list(report.quarantined_ids),
        )
        return report, summary
