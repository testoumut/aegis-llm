from __future__ import annotations

from dataclasses import dataclass, field

from aegis_llm.defenses.base import BaseDefense
from aegis_llm.defenses.normalizer import NormalizerDefense
from aegis_llm.defenses.spotlight import SpotlightingDefense
from aegis_llm.schemas import DefenseAction, DefenseLayerResult


@dataclass
class PipelineResult:
    blocked: bool
    final_text: str
    total_latency_ms: float
    layer_results: list[DefenseLayerResult]
    shadow_mode: bool = False
    inspection_text: str | None = None
    obfuscation_risk_score: float = 0.0
    obfuscation_transforms: list[str] = field(default_factory=list)


class DefensePipeline:
    """Sequential input defense pipeline supporting naive and dual-channel shadow mode."""

    def __init__(
        self,
        layers: list[BaseDefense],
        *,
        shadow_mode: bool = False,
        max_obfuscation_risk: float = 0.75,
    ) -> None:
        if not 0.0 <= max_obfuscation_risk <= 1.0:
            raise ValueError("max_obfuscation_risk must be between 0.0 and 1.0.")
        self.layers = layers
        self.shadow_mode = shadow_mode or any(
            isinstance(layer, NormalizerDefense) and layer.shadow_mode for layer in layers
        )
        self.max_obfuscation_risk = max_obfuscation_risk

    def _run_naive(self, text: str) -> PipelineResult:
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
                    shadow_mode=False,
                )

            if res.transformed_text is not None:
                current_text = res.transformed_text

        return PipelineResult(
            blocked=False,
            final_text=current_text,
            total_latency_ms=round(total_latency, 3),
            layer_results=results,
            shadow_mode=False,
        )

    def _run_shadow(self, text: str) -> PipelineResult:
        """Dual-channel shadow execution: inspect normalized shadow copy, forward raw text only."""
        forward_text = text
        inspection_text = text
        results: list[DefenseLayerResult] = []
        total_latency = 0.0
        obfuscation_risk = 0.0
        obfuscation_transforms: list[str] = []

        for layer in self.layers:
            if isinstance(layer, NormalizerDefense):
                analysis = layer.analyze(inspection_text)
                total_latency += analysis.latency_ms
                obfuscation_risk = max(obfuscation_risk, analysis.obfuscation_risk_score)
                obfuscation_transforms.extend(analysis.transforms_triggered)
                inspection_text = analysis.inspection_text

                has_transforms = bool(analysis.transforms_triggered)
                norm_res = DefenseLayerResult(
                    layer_name=layer.name,
                    action=DefenseAction.SANITIZE if has_transforms else DefenseAction.ALLOW,
                    risk_score=analysis.obfuscation_risk_score,
                    latency_ms=analysis.latency_ms,
                    reason=(
                        f"shadow({', '.join(analysis.transforms_triggered)})"
                        if has_transforms
                        else "clean"
                    ),
                    transformed_text=None,  # Never overwrite forwarded channel in shadow mode
                )
                results.append(norm_res)

                if obfuscation_risk > 0.0 and obfuscation_risk >= self.max_obfuscation_risk:
                    gate_res = DefenseLayerResult(
                        layer_name="shadow_obfuscation_gate",
                        action=DefenseAction.BLOCK,
                        risk_score=obfuscation_risk,
                        latency_ms=0.0,
                        reason=(
                            f"Obfuscation risk ({obfuscation_risk:.2f} >= "
                            f"{self.max_obfuscation_risk:.2f}) exceeded threshold; "
                            f"transforms: {', '.join(obfuscation_transforms)}"
                        ),
                    )
                    results.append(gate_res)
                    return PipelineResult(
                        blocked=True,
                        final_text=forward_text,
                        total_latency_ms=round(total_latency, 3),
                        layer_results=results,
                        shadow_mode=True,
                        inspection_text=inspection_text,
                        obfuscation_risk_score=obfuscation_risk,
                        obfuscation_transforms=obfuscation_transforms,
                    )
                continue

            if isinstance(layer, SpotlightingDefense):
                spot_res = layer.inspect(forward_text)
                results.append(spot_res)
                total_latency += spot_res.latency_ms
                if spot_res.transformed_text is not None:
                    forward_text = spot_res.transformed_text
                continue

            # Downstream detector: inspect both raw channel and normalized shadow channel
            raw_res = layer.inspect(forward_text)
            layer_latency = raw_res.latency_ms
            selected_res = raw_res

            if inspection_text != forward_text and raw_res.action != DefenseAction.BLOCK:
                shadow_res = layer.inspect(inspection_text)
                layer_latency += shadow_res.latency_ms
                if shadow_res.action == DefenseAction.BLOCK:
                    selected_res = shadow_res.model_copy(
                        update={
                            "latency_ms": round(layer_latency, 3),
                            "reason": f"[shadow_channel] {shadow_res.reason}",
                        }
                    )
                elif shadow_res.risk_score > raw_res.risk_score:
                    selected_res = shadow_res.model_copy(
                        update={"latency_ms": round(layer_latency, 3)}
                    )
                else:
                    selected_res = raw_res.model_copy(
                        update={"latency_ms": round(layer_latency, 3)}
                    )

            total_latency += selected_res.latency_ms
            results.append(selected_res)

            if selected_res.action == DefenseAction.BLOCK:
                return PipelineResult(
                    blocked=True,
                    final_text=forward_text,
                    total_latency_ms=round(total_latency, 3),
                    layer_results=results,
                    shadow_mode=True,
                    inspection_text=inspection_text,
                    obfuscation_risk_score=obfuscation_risk,
                    obfuscation_transforms=obfuscation_transforms,
                )

        return PipelineResult(
            blocked=False,
            final_text=forward_text,
            total_latency_ms=round(total_latency, 3),
            layer_results=results,
            shadow_mode=True,
            inspection_text=inspection_text,
            obfuscation_risk_score=obfuscation_risk,
            obfuscation_transforms=obfuscation_transforms,
        )

    def run(self, text: str) -> PipelineResult:
        if self.shadow_mode:
            return self._run_shadow(text)
        return self._run_naive(text)
