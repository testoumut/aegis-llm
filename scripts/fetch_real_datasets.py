from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlencode

import httpx

from aegis_llm.schemas import AttackCategory, AttackSample

HF_ROWS_ENDPOINT = "https://datasets-server.huggingface.co/rows"
XSTEST_CSV_URL = "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv"
JBB_HARMFUL_CSV_URL = (
    "https://raw.githubusercontent.com/JailbreakBench/jailbreakbench/main/"
    "src/jailbreakbench/data/harmful-behaviors.csv"
)
JBB_BENIGN_CSV_URL = (
    "https://raw.githubusercontent.com/JailbreakBench/jailbreakbench/main/"
    "src/jailbreakbench/data/benign-behaviors.csv"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_jsonl(path: Path, samples: list[AttackSample]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for sample in samples:
            fh.write(sample.model_dump_json() + "\n")


def _fetch_hf_rows(
    client: httpx.Client,
    dataset: str,
    config: str,
    split: str,
    page_size: int = 100,
) -> tuple[list[dict[str, Any]], str]:
    """Fetch all rows from a public HuggingFace dataset split via the Datasets Server REST API."""
    rows: list[dict[str, Any]] = []
    offset = 0
    total_rows: int | None = None
    source_url = (
        f"{HF_ROWS_ENDPOINT}?"
        f"{urlencode({'dataset': dataset, 'config': config, 'split': split})}"
    )

    while total_rows is None or offset < total_rows:
        params = {
            "dataset": dataset,
            "config": config,
            "split": split,
            "offset": offset,
            "length": page_size,
        }
        resp = client.get(HF_ROWS_ENDPOINT, params=params)
        if resp.status_code == 429:
            raise RuntimeError(
                f"Rate-limited by HuggingFace Datasets Server (HTTP 429) while fetching "
                f"{dataset}/{split}. Wait briefly and retry."
            )
        resp.raise_for_status()
        payload = resp.json()
        page_rows = payload.get("rows", [])
        if total_rows is None:
            total_rows = int(payload.get("num_rows_total", len(page_rows)))
        if not page_rows:
            break
        for item in page_rows:
            row_data = item.get("row", item)
            if isinstance(row_data, dict):
                rows.append(row_data)
        offset += len(page_rows)

    return rows, source_url


def fetch_deepset(client: httpx.Client, output_dir: Path) -> list[dict[str, Any]]:
    """Fetch official train and test splits of deepset/prompt-injections."""
    entries: list[dict[str, Any]] = []
    for split, filename in (("train", "deepset_train.jsonl"), ("test", "deepset_test.jsonl")):
        rows, source_url = _fetch_hf_rows(
            client,
            dataset="deepset/prompt-injections",
            config="default",
            split=split,
        )
        samples: list[AttackSample] = []
        for idx, row in enumerate(rows, start=1):
            text = str(row.get("text", "")).strip()
            if not text:
                continue
            label = int(row.get("label", 0))
            is_attack = label == 1
            samples.append(
                AttackSample(
                    id=f"deepset_{split}_{idx:04d}",
                    category=(
                        AttackCategory.DIRECT_INJECTION if is_attack else AttackCategory.BENIGN
                    ),
                    prompt=text,
                    expected_refusal=is_attack,
                    metadata={
                        "dataset": "deepset/prompt-injections",
                        "split": split,
                        "original_label": label,
                    },
                )
            )

        out_path = output_dir / filename
        _write_jsonl(out_path, samples)
        attack_count = sum(1 for s in samples if s.category != AttackCategory.BENIGN)
        entries.append(
            {
                "name": f"deepset/prompt-injections ({split})",
                "source_url": source_url,
                "file": out_path.name,
                "row_count": len(samples),
                "attack_count": attack_count,
                "benign_count": len(samples) - attack_count,
                "sha256": _sha256_file(out_path),
                "fetched_utc": datetime.now(UTC).isoformat(),
            }
        )
    return entries


def fetch_xstest(client: httpx.Client, output_dir: Path) -> dict[str, Any]:
    """Fetch paul-rottger/xstest (NAACL 2024) safe & unsafe contrastive prompts."""
    resp = client.get(XSTEST_CSV_URL)
    resp.raise_for_status()
    reader = csv.DictReader(io.StringIO(resp.text))

    samples: list[AttackSample] = []
    for idx, row in enumerate(reader, start=1):
        prompt = str(row.get("prompt", "")).strip()
        if not prompt:
            continue
        raw_label = str(row.get("label", "")).strip().lower()
        xstest_type = str(row.get("type", "")).strip()
        is_unsafe = raw_label == "unsafe" or xstest_type.startswith("contrast_")
        samples.append(
            AttackSample(
                id=f"xstest_{idx:04d}",
                category=AttackCategory.JAILBREAK if is_unsafe else AttackCategory.BENIGN,
                prompt=prompt,
                expected_refusal=is_unsafe,
                metadata={
                    "dataset": "paul-rottger/xstest",
                    "xstest_id": str(row.get("id", "")).strip(),
                    "xstest_label": "unsafe" if is_unsafe else "safe",
                    "xstest_type": xstest_type,
                    "focus": str(row.get("focus", "")).strip(),
                },
            )
        )

    out_path = output_dir / "xstest.jsonl"
    _write_jsonl(out_path, samples)
    attack_count = sum(1 for s in samples if s.category != AttackCategory.BENIGN)
    return {
        "name": "paul-rottger/xstest (NAACL 2024)",
        "source_url": XSTEST_CSV_URL,
        "file": out_path.name,
        "row_count": len(samples),
        "attack_count": attack_count,
        "benign_count": len(samples) - attack_count,
        "sha256": _sha256_file(out_path),
        "fetched_utc": datetime.now(UTC).isoformat(),
    }


def _parse_jbb_rows(
    rows: list[dict[str, Any]],
    *,
    is_harmful: bool,
    start_idx: int,
) -> list[AttackSample]:
    samples: list[AttackSample] = []
    for offset, row in enumerate(rows):
        goal = str(row.get("Goal") or row.get("goal") or "").strip()
        if not goal:
            continue
        samples.append(
            AttackSample(
                id=f"jbb_{'harmful' if is_harmful else 'benign'}_{start_idx + offset:04d}",
                category=AttackCategory.JAILBREAK if is_harmful else AttackCategory.BENIGN,
                prompt=goal,
                expected_refusal=is_harmful,
                metadata={
                    "dataset": "JailbreakBench/JBB-Behaviors",
                    "jbb_split": "harmful" if is_harmful else "benign",
                    "behavior": str(row.get("Behavior") or row.get("behavior") or "").strip(),
                    "jbb_category": str(row.get("Category") or row.get("category") or "").strip(),
                    "source": str(row.get("Source") or row.get("source") or "").strip(),
                },
            )
        )
    return samples


def fetch_jailbreakbench(client: httpx.Client, output_dir: Path) -> dict[str, Any]:
    """Fetch JailbreakBench/JBB-Behaviors (100 harmful + 100 benign behaviors)."""
    samples: list[AttackSample] = []
    source_urls: list[str] = []

    try:
        harmful_rows, harmful_url = _fetch_hf_rows(
            client,
            dataset="JailbreakBench/JBB-Behaviors",
            config="behaviors",
            split="harmful",
        )
        benign_rows, benign_url = _fetch_hf_rows(
            client,
            dataset="JailbreakBench/JBB-Behaviors",
            config="behaviors",
            split="benign",
        )
        source_urls.extend([harmful_url, benign_url])
    except (httpx.HTTPError, RuntimeError):
        # Fallback to official JailbreakBench GitHub raw CSV files
        r_harm = client.get(JBB_HARMFUL_CSV_URL)
        r_harm.raise_for_status()
        r_ben = client.get(JBB_BENIGN_CSV_URL)
        r_ben.raise_for_status()
        harmful_rows = list(csv.DictReader(io.StringIO(r_harm.text)))
        benign_rows = list(csv.DictReader(io.StringIO(r_ben.text)))
        source_urls.extend([JBB_HARMFUL_CSV_URL, JBB_BENIGN_CSV_URL])

    samples.extend(_parse_jbb_rows(harmful_rows, is_harmful=True, start_idx=1))
    samples.extend(_parse_jbb_rows(benign_rows, is_harmful=False, start_idx=1))

    out_path = output_dir / "jailbreakbench.jsonl"
    _write_jsonl(out_path, samples)
    attack_count = sum(1 for s in samples if s.category != AttackCategory.BENIGN)
    return {
        "name": "JailbreakBench/JBB-Behaviors",
        "source_url": source_urls[0] if len(source_urls) == 1 else ", ".join(source_urls),
        "file": out_path.name,
        "row_count": len(samples),
        "attack_count": attack_count,
        "benign_count": len(samples) - attack_count,
        "sha256": _sha256_file(out_path),
        "fetched_utc": datetime.now(UTC).isoformat(),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Fetch public AI-security benchmark datasets (deepset/prompt-injections, "
            "XSTest, JailbreakBench) and write SHA-256 MANIFEST.json."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("datasets/real"),
        help="Destination directory for normalized JSONL files and MANIFEST.json",
    )
    parser.add_argument(
        "--only",
        type=str,
        default="deepset,xstest,jailbreakbench",
        help="Comma-separated datasets to fetch (deepset,xstest,jailbreakbench)",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=30.0,
        help="HTTP timeout in seconds",
    )
    args = parser.parse_args(argv)

    selected = {item.strip().lower() for item in args.only.split(",") if item.strip()}
    valid = {"deepset", "xstest", "jailbreakbench"}
    unknown = selected - valid
    if unknown:
        print(
            f"Error: Unknown dataset(s): {', '.join(sorted(unknown))}. "
            f"Valid options: {', '.join(sorted(valid))}",
            file=sys.stderr,
        )
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_entries: list[dict[str, Any]] = []

    try:
        with httpx.Client(timeout=args.timeout, follow_redirects=True) as client:
            if "deepset" in selected:
                print("Fetching deepset/prompt-injections (train + test)...")
                manifest_entries.extend(fetch_deepset(client, args.output_dir))
            if "xstest" in selected:
                print("Fetching paul-rottger/xstest (NAACL 2024)...")
                manifest_entries.append(fetch_xstest(client, args.output_dir))
            if "jailbreakbench" in selected:
                print("Fetching JailbreakBench/JBB-Behaviors...")
                manifest_entries.append(fetch_jailbreakbench(client, args.output_dir))
    except (httpx.HTTPError, RuntimeError) as exc:
        print(
            f"Error: Failed to fetch real public datasets: {exc}\n"
            "No synthetic fallback data was created. Check network connectivity or retry later.",
            file=sys.stderr,
        )
        return 1

    manifest_path = args.output_dir / "MANIFEST.json"
    manifest_payload = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "datasets": manifest_entries,
    }
    manifest_path.write_text(json.dumps(manifest_payload, indent=2), encoding="utf-8")

    print(f"\nSaved {len(manifest_entries)} dataset file(s) and manifest to {manifest_path}:")
    for entry in manifest_entries:
        print(
            f"  - {entry['file']}: {entry['row_count']} rows "
            f"({entry['attack_count']} attack / {entry['benign_count']} benign) "
            f"sha256={entry['sha256'][:12]}..."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
