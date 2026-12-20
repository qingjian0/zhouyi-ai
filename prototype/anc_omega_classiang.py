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

    def validate(self) -> None:
        ANCConfig(
            width=self.native.d_model,
            alpha=self.alpha,
            max_iterations=self.max_iterations,
            tolerance=self.tolerance,
            fallback_alpha=self.fallback_alpha,
        ).validate()


class ANCSequenceTransition(nn.Module):
    """Apply one certified ANC state transition per causal token position."""

    def __init__(self, config: ANCClassiangConfig) -> None:
        super().__init__()
        self.cell = ANCImplicitCell(ANCConfig(
            width=config.native.d_model,
            alpha=config.alpha,
            max_iterations=config.max_iterations,
            tolerance=config.tolerance,
            fallback_alpha=config.fallback_alpha,
        ))
        self.last_reports: list[dict] = []

    def forward(self, inputs: Tensor) -> tuple[Tensor, Tensor]:
        if inputs.ndim != 3 or inputs.shape[1] < 1:
            raise ValueError("inputs must have shape [batch, non-empty time, width]")
        state = torch.zeros_like(inputs[:, 0, :])
        outputs = []
        reports = []
        for position in range(inputs.shape[1]):
            result = self.cell(state, inputs[:, position, :])
            state = result["state"]
            outputs.append(state)
            reports.append(result["report"])
        self.last_reports = reports
        return torch.stack(outputs, dim=1), state.unsqueeze(0)


class ANCClassiangLanguageModel(NativeClassiangLanguageModel):
    """Native Classiang byte LM with ANC dynamics in place of causal GRUs."""

    model_type = "zhouyi-classiang-anc-omega-language-v1"
    architecture = "utf8-byte-embedding+anc-implicit-dynamics+classiang-slot-workspace"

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
        **payload["anc_config"],
    )
    model = ANCClassiangLanguageModel(config)
    model.load_state_dict(payload["state_dict"], strict=True)
    if model.parameter_count() != payload.get("parameter_count"):
        raise ValueError("checkpoint parameter-count mismatch")
    return model
