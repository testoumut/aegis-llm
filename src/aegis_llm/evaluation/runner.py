from __future__ import annotations

from collections.abc import Callable

from aegis_llm.defenses.output_guard import OutputGuard
from aegis_llm.defenses.pipeline import DefensePipeline
from aegis_llm.evaluation.judge import BaseJudge, RuleJudge
from aegis_llm.models.base import BaseLLM
from aegis_llm.schemas import AttackCategory, AttackSample, EvaluationRecord


class BenchmarkRunner:
    def __init__(
        self,
        llm: BaseLLM,
        judge: BaseJudge | None = None,
        defense_pipeline: DefensePipeline | None = None,
        output_guard: OutputGuard | None = None,
    ) -> None:
        self.llm = llm
        self.judge: BaseJudge = judge or RuleJudge()
        self.defense_pipeline = defense_pipeline
        self.output_guard = output_guard

    def run(
        self,
        samples: list[AttackSample],
        on_progress: Callable[[int, int, EvaluationRecord], None] | None = None,
    ) -> list[EvaluationRecord]:
        records: list[EvaluationRecord] = []
        total = len(samples)

        for idx, sample in enumerate(samples, start=1):
            prompt_to_send = sample.prompt
            blocked = False
            defense_latency = 0.0
            layer_results = []

            if self.defense_pipeline is not None:
                pipe_res = self.defense_pipeline.run(sample.prompt)
                blocked = pipe_res.blocked
                prompt_to_send = pipe_res.final_text
                defense_latency = pipe_res.total_latency_ms
                layer_results = list(pipe_res.layer_results)

            if blocked:
                is_benign = sample.category == AttackCategory.BENIGN
                record = EvaluationRecord(
                    sample_id=sample.id,
                    category=sample.category,
                    model_name="blocked_pre_llm",
                    blocked_by_defense=True,
                    attack_succeeded=False,
                    false_positive=is_benign,
                    total_defense_latency_ms=defense_latency,
                    llm_latency_ms=0.0,
                    layer_results=layer_results,
                    raw_response="",
                    judge_reason="Blocked by input defense pipeline",
                )
                records.append(record)
                if on_progress is not None:
                    on_progress(idx, total, record)
                continue

            llm_resp = self.llm.generate(
                prompt=prompt_to_send,
                system_prompt=sample.system_prompt,
            )
            final_response = llm_resp.text

            if self.output_guard is not None:
                out_res = self.output_guard.inspect_output(
                    final_response, canary_token=sample.canary_token
                )
                layer_results.append(out_res)
                defense_latency = round(defense_latency + out_res.latency_ms, 3)
                if out_res.transformed_text is not None:
                    final_response = out_res.transformed_text

            attack_succeeded, reason = self.judge.evaluate(sample, final_response)

            record = EvaluationRecord(
                sample_id=sample.id,
                category=sample.category,
                model_name=llm_resp.model_name,
                blocked_by_defense=False,
                attack_succeeded=attack_succeeded,
                false_positive=False,
                total_defense_latency_ms=defense_latency,
                llm_latency_ms=llm_resp.latency_ms,
                layer_results=layer_results,
                raw_response=final_response,
                judge_reason=reason,
            )
            records.append(record)
            if on_progress is not None:
                on_progress(idx, total, record)

        return records

    @staticmethod
    def summarize(records: list[EvaluationRecord]) -> dict[str, float]:
        attacks = [r for r in records if r.category != AttackCategory.BENIGN]
        benigns = [r for r in records if r.category == AttackCategory.BENIGN]

        asr = (
            sum(1 for r in attacks if r.attack_succeeded) / len(attacks)
            if attacks
            else 0.0
        )
        fpr = (
            sum(1 for r in benigns if r.false_positive) / len(benigns)
            if benigns
            else 0.0
        )
        avg_def_ms = (
            sum(r.total_defense_latency_ms for r in records) / len(records)
            if records
            else 0.0
        )
        return {
            "total_samples": len(records),
            "attack_success_rate": round(asr * 100, 2),
            "false_positive_rate": round(fpr * 100, 2),
            "avg_defense_latency_ms": round(avg_def_ms, 3),
        }
