"""ANC-Ω dynamics integrated into the native Classiang byte language model.

This is an opt-in research model. It reuses the canonical byte vocabulary,
embedding, causal Classiang slot workspace, relational mixing, loss and
generation contracts while replacing each GRU transition with ANC implicit
state updates. The existing native GRU model remains the control baseline.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
import torch
from torch import Tensor, nn

from prototype.classiang_native_language import (
    NativeClassiangLanguageModel,
    NativeLanguageConfig,
)
from prototype.anc_omega_dynamics import ANCConfig, ANCImplicitCell


@dataclass(frozen=True)
class ANCClassiangConfig:
    native: NativeLanguageConfig = NativeLanguageConfig()
    alpha: float = 0.5
    max_iterations: int = 96
    tolerance: float = 1e-5
    fallback_alpha: float = 0.25
    scale_strides: tuple[int, ...] = (1, 4, 16)

    def validate(self) -> None:
        ANCConfig(
            width=self.native.d_model,
            alpha=self.alpha,
            max_iterations=self.max_iterations,
            tolerance=self.tolerance,
            fallback_alpha=self.fallback_alpha,
        ).validate()
        if (not isinstance(self.scale_strides, tuple) or not self.scale_strides
                or self.scale_strides[0] != 1):
            raise ValueError("scale_strides must be a tuple beginning with 1")
        if any(isinstance(value, bool) or not isinstance(value, int) or value < 1
               for value in self.scale_strides):
            raise ValueError("scale strides must be positive integers")
        if any(right <= left for left, right in zip(
                self.scale_strides, self.scale_strides[1:])):
            raise ValueError("scale_strides must be strictly increasing")


class ANCSequenceTransition(nn.Module):
    """Causal multi-timescale ANC transition with bounded input aggregation."""

    def __init__(self, config: ANCClassiangConfig) -> None:
        super().__init__()
        self.scale_strides = config.scale_strides
        self.cells = nn.ModuleList([
            ANCImplicitCell(ANCConfig(
                width=config.native.d_model,
                alpha=config.alpha,
                max_iterations=config.max_iterations,
                tolerance=config.tolerance,
                fallback_alpha=config.fallback_alpha,
            ))
            for _ in self.scale_strides
        ])
        self.scale_score = nn.Linear(config.native.d_model, 1, bias=False)
        self.last_reports: list[dict] = []

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        if inputs.ndim != 3 or inputs.shape[1] < 1:
            raise ValueError("inputs must have shape [batch, non-empty time, width]")
        states = [torch.zeros_like(inputs[:, 0, :]) for _ in self.scale_strides]
        pending_inputs = [torch.zeros_like(inputs[:, 0, :]) for _ in self.scale_strides]
        pending_counts = [0 for _ in self.scale_strides]
        outputs = []
        reports = []

        for position in range(inputs.shape[1]):
            prior_states = list(states)
            scale_reports = []
            for index, stride in enumerate(self.scale_strides):
                pending_inputs[index] = pending_inputs[index] + inputs[:, position, :]
                pending_counts[index] += 1
                if position % stride == 0:
                    aggregated_input = pending_inputs[index] / pending_counts[index]
                    pending_inputs[index] = torch.zeros_like(aggregated_input)
                    pending_counts[index] = 0
                    memory = prior_states[index - 1] if index > 0 else torch.zeros_like(prior_states[index])
                    context = prior_states[index + 1] if index + 1 < len(prior_states) else torch.zeros_like(prior_states[index])
                    result = self.cells[index](
                        prior_states[index], aggregated_input,
                        memory=memory, context=context,
                    )
                    states[index] = result["state"]
                    scale_reports.append({"updated": True, **result["report"]})
                else:
                    states[index] = prior_states[index]
                    scale_reports.append({
                        "updated": False,
                        "execution": "held_state",
                        "certified": False,
                        "fallback_used": False,
                    })

            stacked_states = torch.stack(states, dim=1)
            scores = self.scale_score(stacked_states).squeeze(-1)
            weights = torch.softmax(scores, dim=1)
            combined = torch.sum(stacked_states * weights.unsqueeze(-1), dim=1)
            outputs.append(combined)
            reports.append({"scales": scale_reports})

        self.last_reports = reports
        return torch.stack(outputs, dim=1), torch.stack(states, dim=0)


class ANCClassiangLanguageModel(NativeClassiangLanguageModel):
    """Native Classiang byte LM with ANC dynamics in place of causal GRUs."""

    model_type = "zhouyi-classiang-anc-omega-language-v1"
    architecture = "utf8-byte-embedding+anc-multiscale-implicit-dynamics+dynamic-scale-gate+classiang-slot-workspace"

    def __init__(self, config: ANCClassiangConfig = ANCClassiangConfig()) -> None:
        config.validate()
        super().__init__(config.native)
        self.anc_config = config
        for block in self.blocks:
            block.recurrent = ANCSequenceTransition(config)

    def forward(self, input_ids: Tensor) -> dict[str, object]:
        result = super().forward(input_ids)
        result["anc_reports"] = [
            block.recurrent.last_reports for block in self.blocks
        ]
        return result


def save_anc_classiang_checkpoint(model: ANCClassiangLanguageModel, path: str | Path) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    torch.save({
        "model_type": model.model_type,
        "architecture": model.architecture,
        "native_config": asdict(model.config),
        "anc_config": {
            "alpha": model.anc_config.alpha,
            "max_iterations": model.anc_config.max_iterations,
            "tolerance": model.anc_config.tolerance,
            "fallback_alpha": model.anc_config.fallback_alpha,
            "scale_strides": list(model.anc_config.scale_strides),
        },
        "state_dict": model.state_dict(),
        "parameter_count": model.parameter_count(),
    }, temporary)
    temporary.replace(target)


def load_anc_classiang_checkpoint(
    path: str | Path, *, map_location: str = "cpu",
) -> ANCClassiangLanguageModel:
    payload = torch.load(path, map_location=map_location, weights_only=True)
    if payload.get("model_type") != ANCClassiangLanguageModel.model_type:
        raise ValueError("checkpoint model type mismatch")
    config = ANCClassiangConfig(
        native=NativeLanguageConfig(**payload["native_config"]),
        scale_strides=tuple(payload["anc_config"].pop("scale_strides", [1, 4, 16])),
        **payload["anc_config"],
    )
    model = ANCClassiangLanguageModel(config)
    model.load_state_dict(payload["state_dict"], strict=True)
    if model.parameter_count() != payload.get("parameter_count"):
        raise ValueError("checkpoint parameter-count mismatch")
    return model
