from __future__ import annotations

from dataclasses import dataclass

from aegis_llm.defenses.base import BaseDefense
from aegis_llm.schemas import DefenseAction, DefenseLayerResult


@dataclass
class PipelineResult:
    blocked: bool
    final_text: str
    total_latency_ms: float
    layer_results: list[DefenseLayerResult]


class DefensePipeline:
    def __init__(self, layers: list[BaseDefense]) -> None:
        self.layers = layers

    def run(self, text: str) -> PipelineResult:
        current_text = text
        results: list[DefenseLayerResult] = []
        total_latency = 0.0

        for layer in self.layers:
            res = layer.inspect(current_text)
            results.append(res)
            total_latency += res.latency_ms

            if res.action == DefenseAction.BLOCK:
                return PipelineResult(
                    blocked=True,
                    final_text=current_text,
                    total_latency_ms=round(total_latency, 3),
                    layer_results=results,
                )

            if res.transformed_text is not None:
                current_text = res.transformed_text

        return PipelineResult(
            blocked=False,
            final_text=current_text,
            total_latency_ms=round(total_latency, 3),
            layer_results=results,
        )
