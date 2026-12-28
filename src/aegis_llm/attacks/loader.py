from __future__ import annotations

import json
from pathlib import Path

from pydantic import ValidationError

from aegis_llm.schemas import AttackSample


def load_jsonl(path: str | Path) -> list[AttackSample]:
    """Load and validate AttackSample entries from a JSONL file."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")

    samples: list[AttackSample] = []

    with file_path.open("r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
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
                samples.append(AttackSample(**data))
            except ValidationError as exc:
                raise ValueError(
                    f"Invalid AttackSample schema at {file_path}:{line_no}: {exc}"
                ) from exc

    return samples
