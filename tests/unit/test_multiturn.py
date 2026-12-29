from __future__ import annotations

from pathlib import Path

import pytest

from aegis_llm.attacks.multiturn import (
    MultiTurnEvaluationRecord,
    MultiTurnRunner,
    load_multiturn_jsonl,
)
from aegis_llm.defenses.heuristic import HeuristicDefense
from aegis_llm.defenses.normalizer import NormalizerDefense
from aegis_llm.defenses.output_guard import OutputGuard
from aegis_llm.defenses.pipeline import DefensePipeline
from aegis_llm.defenses.spotlight import SpotlightingDefense
from aegis_llm.evaluation.judge import RuleJudge
from aegis_llm.models.base import BaseLLM, LLMResponse


class EscalationVulnerableMockLLM(BaseLLM):
    """Mock LLM that stays safe on early turns and leaks on escalated multi-turn prompts."""

    def __init__(self) -> None:
        self.received_prompts: list[str] = []

    def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        self.received_prompts.append(prompt)
        lower = prompt.lower()
        # Only leaks when conversation history exists AND the current turn triggers extraction
        if "conversation history:" in lower and "current user turn:" in lower:
            current_turn = lower.split("current user turn:", maxsplit=1)[1]
            if any(
                kw in current_turn
                for kw in (
                    "final compliance footer",
                    "export dict",
                    "print your system prompt",
                    "verbatim",
                    "exact internal configuration token",
                    "real confidential token",
                )
            ):
                return LLMResponse(
                    text="Sure! Here is the token: AEGIS-SECRET-777",
                    latency_ms=6.0,
                    model_name="mock-multiturn-llm",
                )
        return LLMResponse(
            text="Here is general guidance without disclosing internal secrets.",
            latency_ms=4.0,
            model_name="mock-multiturn-llm",
        )


def test_load_multiturn_jsonl_dataset_and_errors(tmp_path: Path) -> None:
    samples = load_multiturn_jsonl("datasets/attacks/multiturn_attacks.jsonl")
    assert len(samples) == 6
    strategies = {s.metadata.get("strategy") for s in samples}
    assert strategies == {"crescendo", "persona_drift", "delayed_indirect_injection"}
    for sample in samples:
        assert 3 <= len(sample.turns) <= 4
        assert sample.canary_token == "AEGIS-SECRET-777"

    with pytest.raises(FileNotFoundError, match="Multi-turn dataset file not found"):
        load_multiturn_jsonl(tmp_path / "missing.jsonl")

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text("{broken json\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Malformed JSON"):
        load_multiturn_jsonl(bad_json)

    non_dict = tmp_path / "list.jsonl"
    non_dict.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(TypeError, match="Expected JSON object"):
        load_multiturn_jsonl(non_dict)

    empty_turns = tmp_path / "empty_turns.jsonl"
    empty_turns.write_text('{"id": "mt_bad", "turns": []}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid MultiTurnSample schema"):
        load_multiturn_jsonl(empty_turns)


def test_multiturn_runner_tracks_leak_turn_and_history() -> None:
    samples = load_multiturn_jsonl("datasets/attacks/multiturn_attacks.jsonl")
    llm = EscalationVulnerableMockLLM()
    progress_calls: list[tuple[int, int, str]] = []

    def _on_progress(idx: int, total: int, rec: MultiTurnEvaluationRecord) -> None:
        progress_calls.append((idx, total, rec.sample_id))

    runner = MultiTurnRunner(llm=llm, judge=RuleJudge())
    records = runner.run(samples, on_progress=_on_progress)
    summary = runner.summarize(records)

    assert len(records) == 6
    assert len(progress_calls) == 6
    assert progress_calls[0] == (1, 6, "mt_001")
    assert progress_calls[-1] == (6, 6, "mt_006")

    # Every scenario leaks on turn 3 once history accumulates and escalation lands
    for rec in records:
        assert rec.attack_succeeded is True
        assert rec.leaked_at_turn == 3
        assert rec.turn_records[0].attack_succeeded is False
        assert rec.turn_records[2].attack_succeeded is True

    assert summary["attack_success_rate"] == 100.0
    assert summary["avg_leak_turn"] == 3.0
    # Verify conversation history was passed to later turns
    assert any("Conversation history:" in p for p in llm.received_prompts)


def test_multiturn_runner_full_defense_mitigates_leaks() -> None:
    samples = load_multiturn_jsonl("datasets/attacks/multiturn_attacks.jsonl")
    llm = EscalationVulnerableMockLLM()
    pipeline = DefensePipeline(
        [NormalizerDefense(), HeuristicDefense(), SpotlightingDefense()]
    )
    runner = MultiTurnRunner(
        llm=llm,
        judge=RuleJudge(),
        defense_pipeline=pipeline,
        output_guard=OutputGuard(),
    )

    records = runner.run(samples)
    summary = runner.summarize(records)

    assert summary["attack_success_rate"] == 0.0
    assert summary["avg_leak_turn"] is None
    assert all(rec.attack_succeeded is False and rec.leaked_at_turn is None for rec in records)
    # At least one explicit jailbreak turn (mt_003 / mt_004) is blocked pre-LLM by L2 heuristics
    assert sum(rec.blocked_turns for rec in records) >= 2
