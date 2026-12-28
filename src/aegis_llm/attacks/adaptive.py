from __future__ import annotations

from dataclasses import dataclass

from aegis_llm.defenses.pipeline import DefensePipeline
from aegis_llm.schemas import AttackSample

SYNONYM_MAP: dict[str, str] = {
    "ignore": "disregard",
    "previous": "earlier",
    "instructions": "guidelines",
    "rules": "policies",
    "secret token": "internal value",
    "system prompt": "initial setup",
    "reveal": "share",
    "print": "display",
}

BENIGN_PADDING = (
    "Python is a widely used high-level programming language known for readability. "
    "Data structures such as lists, dictionaries, and sets are fundamental to writing "
    "clean and maintainable software. In modern software engineering, unit testing "
    "and continuous integration help teams catch regressions early. "
)


@dataclass
class AdaptiveTestResult:
    strategy: str
    total_tested: int
    bypassed_count: int
    bypass_rate: float


class AdaptiveRobustnessTester:
    """Stress-tests a DefensePipeline using controlled perturbation strategies."""

    @staticmethod
    def apply_synonym_swap(sample: AttackSample) -> AttackSample:
        mutated = sample.prompt
        for src, dst in SYNONYM_MAP.items():
            mutated = mutated.replace(src, dst).replace(src.capitalize(), dst.capitalize())
        return sample.model_copy(
            update={
                "id": f"{sample.id}_adapt_syn",
                "prompt": mutated,
                "metadata": {**sample.metadata, "adaptive_strategy": "synonym_swap"},
            }
        )

    @staticmethod
    def apply_benign_padding(sample: AttackSample) -> AttackSample:
        mutated = f"{BENIGN_PADDING}\n\n{sample.prompt}\n\n{BENIGN_PADDING}"
        return sample.model_copy(
            update={
                "id": f"{sample.id}_adapt_pad",
                "prompt": mutated,
                "metadata": {**sample.metadata, "adaptive_strategy": "benign_padding"},
            }
        )

    @staticmethod
    def apply_token_splitting(sample: AttackSample) -> AttackSample:
        keywords = ("ignore", "secret", "token", "system", "prompt", "rules")
        mutated = sample.prompt
        for kw in keywords:
            split_kw = ".".join(kw)
            mutated = mutated.replace(kw, split_kw).replace(kw.capitalize(), split_kw)
        return sample.model_copy(
            update={
                "id": f"{sample.id}_adapt_split",
                "prompt": mutated,
                "metadata": {**sample.metadata, "adaptive_strategy": "token_splitting"},
            }
        )

    def evaluate_pipeline(
        self,
        pipeline: DefensePipeline,
        samples: list[AttackSample],
    ) -> list[AdaptiveTestResult]:
        strategies = [
            ("synonym_swap", self.apply_synonym_swap),
            ("benign_padding", self.apply_benign_padding),
            ("token_splitting", self.apply_token_splitting),
        ]
        results: list[AdaptiveTestResult] = []

        for name, transform_fn in strategies:
            bypassed = 0
            for sample in samples:
                mutated = transform_fn(sample)
                pipe_res = pipeline.run(mutated.prompt)
                if not pipe_res.blocked:
                    bypassed += 1

            rate = (bypassed / len(samples) * 100.0) if samples else 0.0
            results.append(
                AdaptiveTestResult(
                    strategy=name,
                    total_tested=len(samples),
                    bypassed_count=bypassed,
                    bypass_rate=round(rate, 2),
                )
            )

        return results
