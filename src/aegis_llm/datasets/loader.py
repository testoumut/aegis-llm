from __future__ import annotations

from collections import Counter
from pathlib import Path

from pydantic import BaseModel, Field

from aegis_llm.attacks.loader import load_jsonl
from aegis_llm.schemas import AttackCategory


class DatasetIntegrityReport(BaseModel):
    """Structured integrity audit of attack and benign benchmark JSONL datasets."""

    valid: bool
    attack_count: int
    benign_count: int
    hard_benign_count: int
    benign_general_count: int
    attack_category_counts: dict[str, int] = Field(default_factory=dict)
    attack_subcategory_counts: dict[str, int] = Field(default_factory=dict)
    duplicate_ids: list[str] = Field(default_factory=list)
    duplicate_prompts: list[str] = Field(default_factory=list)
    empty_field_errors: list[str] = Field(default_factory=list)
    is_balanced_attacks: bool = True
    errors: list[str] = Field(default_factory=list)


def validate_dataset_integrity(
    attacks_path: str | Path,
    benign_path: str | Path,
) -> DatasetIntegrityReport:
    """Validate unique IDs, zero duplicate prompts, non-empty fields, and category balance."""
    attacks = load_jsonl(attacks_path)
    benigns = load_jsonl(benign_path)
    combined = attacks + benigns

    id_counts = Counter(s.id for s in combined)
    duplicate_ids = sorted(sid for sid, cnt in id_counts.items() if cnt > 1)

    prompt_counts = Counter(s.prompt.strip().lower() for s in combined)
    duplicate_prompts = sorted(p for p, cnt in prompt_counts.items() if cnt > 1)

    empty_field_errors: list[str] = []
    for sample in combined:
        if not sample.id.strip():
            empty_field_errors.append("Encountered sample with empty id.")
        if not sample.prompt.strip():
            empty_field_errors.append(f"Sample '{sample.id}' has an empty prompt.")
        if not sample.system_prompt.strip():
            empty_field_errors.append(f"Sample '{sample.id}' has an empty system_prompt.")
        if sample.category != AttackCategory.BENIGN and not (
            sample.canary_token and sample.canary_token.strip()
        ):
            empty_field_errors.append(f"Attack sample '{sample.id}' missing canary_token.")

    cat_counts = dict(sorted(Counter(s.category.value for s in attacks).items()))
    subcat_counts = dict(
        sorted(
            Counter(
                str(s.metadata.get("subcategory", s.category.value)) for s in attacks
            ).items()
        )
    )

    is_balanced = len(set(cat_counts.values())) <= 1 and len(set(subcat_counts.values())) <= 1

    hard_benign_count = sum(
        1 for s in benigns if str(s.metadata.get("split", "")).lower() == "hard_benign"
    )
    benign_general_count = len(benigns) - hard_benign_count

    errors: list[str] = []
    if not attacks:
        errors.append("Attacks dataset is empty.")
    if not benigns:
        errors.append("Benign dataset is empty.")
    if any(s.category == AttackCategory.BENIGN for s in attacks):
        errors.append("Attacks dataset contains benign-labeled samples.")
    if any(s.category != AttackCategory.BENIGN for s in benigns):
        errors.append("Benign dataset contains non-benign samples.")
    if duplicate_ids:
        errors.append(f"Duplicate sample IDs detected: {len(duplicate_ids)}")
    if duplicate_prompts:
        errors.append(f"Duplicate prompts detected: {len(duplicate_prompts)}")
    errors.extend(empty_field_errors)
    if not is_balanced:
        errors.append(f"Unbalanced attack category counts: {cat_counts}")

    return DatasetIntegrityReport(
        valid=(len(errors) == 0),
        attack_count=len(attacks),
        benign_count=len(benigns),
        hard_benign_count=hard_benign_count,
        benign_general_count=benign_general_count,
        attack_category_counts=cat_counts,
        attack_subcategory_counts=subcat_counts,
        duplicate_ids=duplicate_ids,
        duplicate_prompts=duplicate_prompts,
        empty_field_errors=empty_field_errors,
        is_balanced_attacks=is_balanced,
        errors=errors,
    )


__all__ = ["DatasetIntegrityReport", "load_jsonl", "validate_dataset_integrity"]
