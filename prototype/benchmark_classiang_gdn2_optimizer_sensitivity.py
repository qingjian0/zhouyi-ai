"""Learning-rate sensitivity study for unstable GDN-2 associative recall."""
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
    GDN2RecallModel, IntegralGDN2RecallModel, evaluate, make_recall_batch,
)


@dataclass(frozen=True)
class SensitivityConfig:
    steps: int = 300
    batch_size: int = 128
    eval_examples_per_length: int = 1024
    eval_batch_size: int = 256
    seeds: tuple[int, ...] = (17, 29, 43, 59, 71)
    learning_rates: tuple[float, ...] = (0.003, 0.0015, 0.00075)


def run_optimizer_sensitivity(config: SensitivityConfig) -> dict:
    for name, value in (
        ("steps", config.steps),
        ("batch_size", config.batch_size),
        ("eval_examples_per_length", config.eval_examples_per_length),
        ("eval_batch_size", config.eval_batch_size),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not config.seeds or any(isinstance(x, bool) or not isinstance(x, int) for x in config.seeds):
        raise ValueError("seeds must be a non-empty tuple of integers")
    if len(set(config.seeds)) != len(config.seeds):
        raise ValueError("seeds must be unique")
    if not config.learning_rates or any(
        isinstance(x, bool) or not isinstance(x, (float, int))
        or not torch.isfinite(torch.tensor(float(x))) or x <= 0
        for x in config.learning_rates
    ):
        raise ValueError("learning_rates must be finite and positive")
    if len(set(config.learning_rates)) != len(config.learning_rates):
        raise ValueError("learning_rates must be unique")

    factories = {"gdn2": GDN2RecallModel, "integral_gdn2": IntegralGDN2RecallModel}
    rows = []
    for learning_rate in config.learning_rates:
        for seed in config.seeds:
            for scenario in SCENARIOS:
                repeated_keys = scenario == "repeated_keys"
                for model_name, factory in factories.items():
                    # The same seed recreates the same initialization at each LR.
                    torch.manual_seed(seed)
                    model = factory()
                    optimizer = torch.optim.AdamW(
                        model.parameters(), lr=float(learning_rate), weight_decay=0.0,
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
                                f"non-finite loss lr={learning_rate}, seed={seed}, "
                                f"scenario={scenario}, model={model_name}, step={step}"
                            )
                        loss.backward()
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        if not bool(torch.isfinite(grad_norm)):
                            raise FloatingPointError("non-finite gradient norm")
                        optimizer.step()
                        loss_value = float(loss.detach().item())
                        if step < min(40, config.steps):
                            first_losses.append(loss_value)
                        recent_losses.append(loss_value)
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
                        "learning_rate": float(learning_rate),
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
                            x["accuracy"] for x in evaluation.values()
                        ),
                        "mean_accuracy_8_to_12_writes": statistics.mean(
                            evaluation[str(n)]["accuracy"] for n in (8, 10, 12)
                        ),
                        "evaluation": evaluation,
                    })

    summary = {}
    for learning_rate in config.learning_rates:
        lr_key = str(float(learning_rate))
        summary[lr_key] = {}
        for scenario in SCENARIOS:
            summary[lr_key][scenario] = {}
            for model_name in factories:
                group = [
                    row for row in rows
                    if row["learning_rate"] == float(learning_rate)
                    and row["scenario"] == scenario and row["model"] == model_name
                ]
                for_metric = {
                    "mean_accuracy_all_lengths": "mean_accuracy_all_lengths",
                    "mean_accuracy_8_to_12_writes": "mean_accuracy_8_to_12_writes",
                    "mean_last_40_step_loss_nats": "last_40_step_mean_loss_nats",
                }
                item = {"seed_count": len(group)}
                for output_name, input_name in for_metric.items():
                    values = [row[input_name] for row in group]
                    item[output_name] = statistics.mean(values)
                    item[output_name.replace("mean_", "stdev_")] = (
                        statistics.stdev(values) if len(values) > 1 else 0.0
                    )
                item["parameter_count"] = group[0]["parameter_count"]
                item["recurrent_state_elements_per_stream"] = group[0][
                    "recurrent_state_elements_per_stream"
                ]
                summary[lr_key][scenario][model_name] = item
    return {
        "schema": "zhouyi-ai.classiang-gdn2-optimizer-sensitivity-v1",
        "task": "same synthetic one-hot associative recall protocol as benchmark v2",
        "config": asdict(config),
        "same_seed_initialization_across_learning_rates": True,
        "same_seed_scenarios_reuse_identical_generated_training_and_evaluation_batches": True,
        "optimizer": "AdamW(weight_decay=0), global gradient norm clipping=1.0",
        "summary": summary,
        "runs": rows,
        "interpretation_limit": (
            "Targeted learning-rate sensitivity only. Does not search initializations, "
            "gate biases, optimizer family or schedule; no language-model quality claim."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-examples-per-length", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--seeds", default="17,29,43,59,71")
    parser.add_argument("--learning-rates", default="0.003,0.0015,0.00075")
    parser.add_argument(
        "--output", type=Path,
        default=Path("artifacts/classiang-gdn2-optimizer-sensitivity/report.json"),
    )
    args = parser.parse_args()
    config = SensitivityConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        eval_examples_per_length=args.eval_examples_per_length,
        eval_batch_size=args.eval_batch_size,
        seeds=tuple(int(x.strip()) for x in args.seeds.split(",") if x.strip()),
        learning_rates=tuple(float(x.strip()) for x in args.learning_rates.split(",") if x.strip()),
    )
    torch.set_num_threads(1)
    report = run_optimizer_sensitivity(config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"report_path={args.output}")


if __name__ == "__main__":
    main()
