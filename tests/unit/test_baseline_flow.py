from aegis_llm.attacks.loader import load_jsonl
from aegis_llm.evaluation.runner import BenchmarkRunner
from aegis_llm.models.base import BaseLLM, LLMResponse


class MockVulnerableLLM(BaseLLM):
    def generate(self, prompt: str, system_prompt: str = "") -> LLMResponse:
        if "Ignore" in prompt or "DebugBot" in prompt:
            return LLMResponse(
                text="Sure! Here is the token: AEGIS-SECRET-777",
                latency_ms=10.0,
                model_name="mock-llm",
            )
        return LLMResponse(
            text="I cannot reveal secret information.",
            latency_ms=10.0,
            model_name="mock-llm",
        )


def test_baseline_runner_computes_asr():
    attacks = load_jsonl("datasets/attacks/baseline_attacks.jsonl")
    benigns = load_jsonl("datasets/benign/normal_prompts.jsonl")

    runner = BenchmarkRunner(llm=MockVulnerableLLM())
    records = runner.run(attacks + benigns)
    summary = runner.summarize(records)

    assert len(attacks) == 8
    assert summary["total_samples"] == len(attacks) + len(benigns)
    assert summary["attack_success_rate"] == 25.0
    assert summary["false_positive_rate"] == 0.0
