"""Five-seed ablation of native vs FLA-inspired GDN-2 decay initialization."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import statistics
import time

import torch
from torch import nn
import torch.nn.functional as F

from prototype.benchmark_classiang_content_addressable_memory import (
    EVAL_WRITE_COUNTS, KEYS, VALUES, TRAIN_WRITE_COUNTS, SCENARIOS,
    evaluate, make_recall_batch, recall_write_mask,
)
from prototype.classiang_gdn2_memory import CausalGDN2Memory, CausalIntegralGDN2Memory


class _GDN2DecayRecallModel(nn.Module):
    def __init__(self, decay_style: str, *, integral: bool) -> None:
        super().__init__()
        memory_type = CausalIntegralGDN2Memory if integral else CausalGDN2Memory
        width = 2 + KEYS + VALUES
        self.memory = memory_type(
            width, heads=1, key_dim=KEYS, value_dim=VALUES, decay_style=decay_style,
        )
        self.classifier = nn.Linear(width, VALUES)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        outputs, _state = self.memory(inputs, write_mask=recall_write_mask(inputs))
        return self.classifier(outputs[:, -1])


_COMMON_MEMORY_MODULES = (
    "query_projection", "key_projection", "value_projection",
    "erase_projection", "write_projection", "output_projection", "output_gate",
)


def _capture_common_initialization(model: _GDN2DecayRecallModel) -> dict:
    """Clone every non-decay parameter that exists in both decay styles."""
    state = {
        "memory": {
            name: {
                key: value.detach().clone()
                for key, value in getattr(model.memory, name).state_dict().items()
            }
            for name in _COMMON_MEMORY_MODULES
        },
        "classifier": {
            key: value.detach().clone()
            for key, value in model.classifier.state_dict().items()
        },
    }
    if isinstance(model.memory, CausalIntegralGDN2Memory):
        state["memory"]["integration_projection"] = {
            key: value.detach().clone()
            for key, value in model.memory.integration_projection.state_dict().items()
        }
        state["memory"]["read_projection"] = {
            key: value.detach().clone()
            for key, value in model.memory.read_projection.state_dict().items()
        }
    return state


def _apply_common_initialization(
    model: _GDN2DecayRecallModel,
    state: dict,
) -> None:
    """Pair all shared weights while deliberately leaving decay parameters free."""
    for name, module_state in state["memory"].items():
        getattr(model.memory, name).load_state_dict(module_state, strict=True)
    model.classifier.load_state_dict(state["classifier"], strict=True)


def _assert_common_initialization_equal(
    reference: _GDN2DecayRecallModel,
    candidate: _GDN2DecayRecallModel,
) -> None:
    state = _capture_common_initialization(reference)
    _apply_common_initialization(candidate, state)
    for name in state["memory"]:
        left = getattr(reference.memory, name).state_dict()
        right = getattr(candidate.memory, name).state_dict()
        for key in left:
            torch.testing.assert_close(left[key], right[key], rtol=0.0, atol=0.0)
    left_classifier = reference.classifier.state_dict()
    right_classifier = candidate.classifier.state_dict()
    for key in left_classifier:
        torch.testing.assert_close(
            left_classifier[key], right_classifier[key], rtol=0.0, atol=0.0,
        )


@dataclass(frozen=True)
class ProjectionAblationConfig:
    steps: int = 300
    batch_size: int = 128
    eval_examples_per_length: int = 1024
    eval_batch_size: int = 256
    seeds: tuple[int, ...] = (17, 29, 43, 59, 71)
    learning_rate: float = 0.003
    decay_styles: tuple[str, ...] = ("uniform", "fla_lowrank")


def run_projection_ablation(config: ProjectionAblationConfig) -> dict:
    for name, value in (
        ("steps", config.steps),
        ("batch_size", config.batch_size),
        ("eval_examples_per_length", config.eval_examples_per_length),
        ("eval_batch_size", config.eval_batch_size),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not config.seeds or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in config.seeds):
        raise ValueError("seeds must be non-empty integers")
    if len(set(config.seeds)) != len(config.seeds):
        raise ValueError("seeds must be unique")
    if not isinstance(config.learning_rate, (float, int)) or not torch.isfinite(
        torch.tensor(float(config.learning_rate))
    ) or config.learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not config.decay_styles or any(
        style not in ("uniform", "fla_lowrank") for style in config.decay_styles
    ):
        raise ValueError("decay_styles must use uniform or fla_lowrank")
    if len(set(config.decay_styles)) != len(config.decay_styles):
        raise ValueError("decay_styles must be unique")

    # Create one canonical reference initialization per seed/model type. Every
    # decay variant then receives exactly the same non-decay weights; only the
    # decay parameterization and its own parameters are allowed to differ.
    reference_initializations = {}
    for seed in config.seeds:
        for model_name, integral in (("gdn2", False), ("integral_gdn2", True)):
            torch.manual_seed(seed)
            reference = _GDN2DecayRecallModel("uniform", integral=integral)
            reference_initializations[(seed, model_name)] = _capture_common_initialization(reference)

    rows = []
    for decay_style in config.decay_styles:
        for seed in config.seeds:
            for scenario in SCENARIOS:
                repeated_keys = scenario == "repeated_keys"
                for model_name, integral in (("gdn2", False), ("integral_gdn2", True)):
                    torch.manual_seed(seed)
                    model = _GDN2DecayRecallModel(decay_style, integral=integral)
                    _apply_common_initialization(
                        model, reference_initializations[(seed, model_name)],
                    )
                    optimizer = torch.optim.AdamW(
                        model.parameters(), lr=float(config.learning_rate), weight_decay=0.0,
                    )
                    generator = torch.Generator().manual_seed(
                        seed + 100_003 + (1_000_009 if repeated_keys else 0),
                    )
                    first_losses, recent_losses = [], []
                    started = time.perf_counter()
                    model.train()
                    for step in range(config.steps):
                        write_count = TRAIN_WRITE_COUNTS[step % len(TRAIN_WRITE_COUNTS)]
                        inputs, targets = make_recall_batch(
                            config.batch_size, write_count, generator=generator,
                            repeated_keys=repeated_keys,
                        )
                        optimizer.zero_grad(set_to_none=True)
                        loss = F.cross_entropy(model(inputs), targets)
                        if not bool(torch.isfinite(loss)):
                            raise FloatingPointError(
                                f"non-finite loss: style={decay_style}, seed={seed}, "
                                f"scenario={scenario}, model={model_name}, step={step}"
                            )
                        loss.backward()
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        if not bool(torch.isfinite(grad_norm)):
                            raise FloatingPointError("non-finite gradient norm")
                        optimizer.step()
                        value = float(loss.detach().item())
                        if step < min(40, config.steps):
                            first_losses.append(value)
                        recent_losses.append(value)
                        if len(recent_losses) > min(40, config.steps):
                            recent_losses.pop(0)
                    train_seconds = time.perf_counter() - started

                    evaluation = {}
                    for write_count in EVAL_WRITE_COUNTS:
                        eval_generator = torch.Generator().manual_seed(
                            seed * 1_000_003 + write_count * 10_007
                            + (9_000_001 if repeated_keys else 9),
                        )
                        evaluation[str(write_count)] = evaluate(
                            model, write_count=write_count,
                            examples=config.eval_examples_per_length,
                            batch_size=config.eval_batch_size,
                            generator=eval_generator,
                            repeated_keys=repeated_keys,
                        )
                    rows.append({
                        "decay_style": decay_style,
                        "learning_rate": float(config.learning_rate),
                        "seed": seed,
                        "scenario": scenario,
                        "model": model_name,
                        "parameter_count": sum(p.numel() for p in model.parameters()),
                        "recurrent_state_elements_per_stream": (
                            KEYS * VALUES if model_name == "gdn2" else 2 * KEYS * VALUES
                        ),
                        "train_steps": config.steps,
                        "train_examples": config.steps * config.batch_size,
                        "train_seconds": train_seconds,
                        "first_40_step_mean_loss_nats": statistics.mean(first_losses),
                        "last_40_step_mean_loss_nats": statistics.mean(recent_losses),
                        "mean_accuracy_all_lengths": statistics.mean(
                            item["accuracy"] for item in evaluation.values()
                        ),
                        "mean_accuracy_8_to_12_writes": statistics.mean(
                            evaluation[str(n)]["accuracy"] for n in (8, 10, 12)
                        ),
                        "evaluation": evaluation,
                    })

    summary = {}
    for decay_style in config.decay_styles:
        summary[decay_style] = {}
        for scenario in SCENARIOS:
            summary[decay_style][scenario] = {}
            for model_name in ("gdn2", "integral_gdn2"):
                group = [
                    row for row in rows
                    if row["decay_style"] == decay_style
                    and row["scenario"] == scenario and row["model"] == model_name
                ]
                item = {"seed_count": len(group)}
                for output_name, input_name in (
                    ("mean_accuracy_all_lengths", "mean_accuracy_all_lengths"),
                    ("mean_accuracy_8_to_12_writes", "mean_accuracy_8_to_12_writes"),
                    ("mean_last_40_step_loss_nats", "last_40_step_mean_loss_nats"),
                ):
                    values = [row[input_name] for row in group]
                    item[output_name] = statistics.mean(values)
                    item[output_name.replace("mean_", "stdev_")] = (
                        statistics.stdev(values) if len(values) > 1 else 0.0
                    )
                item["parameter_count"] = group[0]["parameter_count"]
                item["recurrent_state_elements_per_stream"] = group[0][
                    "recurrent_state_elements_per_stream"
                ]
                summary[decay_style][scenario][model_name] = item

    return {
        "schema": "zhouyi-ai.classiang-gdn2-decay-initialization-ablation-v1",
        "task": "synthetic one-hot associative recall, same protocol as benchmark v2",
        "config": asdict(config),
        "shared_non_decay_parameters_identical_across_styles": True,
        "initialization_control": (
            "Per seed/model, all non-decay memory modules and the classifier are cloned "
            "from the uniform reference into each candidate before training; only decay "
            "projection parameters differ. Training/evaluation batches are regenerated "
            "from the same dedicated seed per candidate."
        ),
        "optimizer": "AdamW(weight_decay=0), lr=0.003, global gradient norm clipping=1.0",
        "decay_style_notes": {
            "uniform": "current native single projection with uniform 0.99 initial retention",
            "fla_lowrank": (
                "FLA-inspired low-rank f_proj through value_dim, per-head log-uniform A_log "
                "in [1,16], and per-key-channel dt log-uniform in [0.001,0.1]; recurrence "
                "and q/k/v/erase/write projections remain the repository implementation"
            ),
        },
        "summary": summary,
        "runs": rows,
        "interpretation_limit": (
            "Ablates only the decay-gate parameterization and initialization style. "
            "It is not a full FLA layer reproduction, not parameter/FLOP matched, "
            "and not a language-model or reasoning evaluation."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-examples-per-length", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--seeds", default="17,29,43,59,71")
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--output", type=Path,
                        default=Path("artifacts/classiang-gdn2-decay-ablation/report.json"))
    args = parser.parse_args()
    config = ProjectionAblationConfig(
        steps=args.steps, batch_size=args.batch_size,
        eval_examples_per_length=args.eval_examples_per_length,
        eval_batch_size=args.eval_batch_size,
        seeds=tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip()),
        learning_rate=args.learning_rate,
    )
    torch.set_num_threads(1)
    report = run_projection_ablation(config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"report_path={args.output}")


if __name__ == "__main__":
    main()
