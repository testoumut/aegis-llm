from __future__ import annotations

import json
from pathlib import Path

from aegis_llm.schemas import AttackSample


def load_jsonl(path: str | Path) -> list[AttackSample]:
    file_path = Path(path)
    samples: list[AttackSample] = []

    with file_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            data = json.loads(line)
            samples.append(AttackSample(**data))

    return samples
