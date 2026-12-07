"""Train and evaluate tiny in-context key/value recall models.

This is a synthetic mechanism benchmark, not a natural-language capability test.
Each sequence contains fresh key/value writes followed by one query. Models
train on 2-6 writes and are evaluated on both seen and longer 8-12 write lists.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import random
import time

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from prototype.classiang_content_addressable_memory import (
    CausalContentAddressableMemory,
    CausalDeltaRuleMemory,
)
from prototype.classiang_parallel_scan import CausalParallelScanMixer


KEYS = 16
VALUES = 8
INPUT_WIDTH = 2 + KEYS + VALUES
TRAIN_WRITE_COUNTS = (2, 3, 4, 5, 6)
EVAL_WRITE_COUNTS = (2, 4, 6, 8, 10, 12)
SCENARIOS = ("unique_keys", "repeated_keys")


def make_recall_batch(
    batch_size: int,
    write_count: int,
    *,
    generator: torch.Generator,
    repeated_keys: bool = False,
) -> tuple[Tensor, Tensor]:
    """Build fresh random, per-sequence mappings and one query at the final step."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be positive")
    if isinstance(write_count, bool) or not isinstance(write_count, int) or not 1 <= write_count <= KEYS:
        raise ValueError(f"write_count must be in [1, {KEYS}]")

    rows = torch.arange(batch_size)
    positions = torch.arange(write_count)
    # Unique-key episodes test recall; repeated-key episodes test update/overwrite.
    if repeated_keys:
        keys = torch.randint(KEYS, (batch_size, write_count), generator=generator)
    else:
        keys = torch.rand(batch_size, KEYS, generator=generator).argsort(dim=-1)[:, :write_count]
    values = torch.randint(VALUES, (batch_size, write_count), generator=generator)
    query_slots = torch.randint(write_count, (batch_size,), generator=generator)
    query_keys = keys[rows, query_slots]
    matches = keys.eq(query_keys.unsqueeze(-1))
    last_positions = write_count - 1 - matches.flip(dims=(1,)).to(torch.long).argmax(dim=1)
    targets = values[rows, last_positions]

    inputs = torch.zeros(batch_size, write_count + 1, INPUT_WIDTH)
    inputs[:, :write_count, 0] = 1.0  # WRITE role
    inputs[rows[:, None], positions[None, :], 2 + keys] = 1.0
    inputs[rows[:, None], positions[None, :], 2 + KEYS + values] = 1.0
    inputs[:, -1, 1] = 1.0  # QUERY role
    inputs[rows, -1, 2 + query_keys] = 1.0
    return inputs, targets


class ContentAddressedRecallModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.memory = CausalContentAddressableMemory(
            INPUT_WIDTH, heads=1, key_dim=KEYS, value_dim=VALUES,
        )
        self.classifier = nn.Linear(INPUT_WIDTH, VALUES)

    def forward(self, inputs: Tensor) -> Tensor:
        outputs, _state = self.memory(inputs)
        return self.classifier(outputs[:, -1])


class DeltaRuleRecallModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.memory = CausalDeltaRuleMemory(
            INPUT_WIDTH, heads=1, key_dim=KEYS, value_dim=VALUES,
        )
        self.classifier = nn.Linear(INPUT_WIDTH, VALUES)

    def forward(self, inputs: Tensor) -> Tensor:
        outputs, _state = self.memory(inputs)
        return self.classifier(outputs[:, -1])


class DiagonalScanRecallModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scan = CausalParallelScanMixer(INPUT_WIDTH)
        self.classifier = nn.Linear(INPUT_WIDTH, VALUES)

    def forward(self, inputs: Tensor) -> Tensor:
        states, _state = self.scan(inputs)
        return self.classifier(states[:, -1])


class GRURecallControl(nn.Module):
    """Plain same-width PyTorch GRU control; not the repository's full #719 model."""
    def __init__(self) -> None:
        super().__init__()
        self.gru = nn.GRU(INPUT_WIDTH, INPUT_WIDTH, batch_first=True)
        self.classifier = nn.Linear(INPUT_WIDTH, VALUES)

    def forward(self, inputs: Tensor) -> Tensor:
        states, _state = self.gru(inputs)
        return self.classifier(states[:, -1])


class DeltaRuleRecallModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.memory = CausalDeltaRuleMemory(
            INPUT_WIDTH, heads=1, key_dim=KEYS, value_dim=VALUES,
        )
        self.classifier = nn.Linear(INPUT_WIDTH, VALUES)

    def forward(self, inputs: Tensor) -> Tensor:
        outputs, _state = self.memory(inputs)
        return self.classifier(outputs[:, -1])


class NoMemoryRecallBaseline(nn.Module):
    """Query-only control; it cannot observe the earlier key/value writes."""
    def __init__(self) -> None:
        super().__init__()
        self.classifier = nn.Linear(INPUT_WIDTH, VALUES)

    def forward(self, inputs: Tensor) -> Tensor:
        return self.classifier(inputs[:, -1])


def _parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def _state_elements(model_name: str) -> int:
    if model_name == "content_addressable":
        return KEYS * VALUES + KEYS
    if model_name == "delta_rule":
        return KEYS * VALUES
    if model_name == "no_memory":
        return 0
    return INPUT_WIDTH


@torch.no_grad()
def evaluate(
    model: nn.Module,
    *,
    write_count: int,
    examples: int,
    batch_size: int,
    generator: torch.Generator,
    repeated_keys: bool = False,
) -> dict:
    model.eval()
    correct = 0
    total = 0
    loss_sum = 0.0
    remaining = examples
    while remaining:
        count = min(batch_size, remaining)
        inputs, targets = make_recall_batch(
            count, write_count, generator=generator, repeated_keys=repeated_keys,
        )
        logits = model(inputs)
        loss_sum += float(F.cross_entropy(logits, targets, reduction="sum").item())
        correct += int((logits.argmax(dim=-1) == targets).sum().item())
        total += count
        remaining -= count
    return {
        "examples": total,
        "accuracy": correct / max(1, total),
        "nll_nats_per_query": loss_sum / max(1, total),
    }


@dataclass(frozen=True)
class RunConfig:
    steps: int = 300
    batch_size: int = 128
    eval_examples_per_length: int = 1024
    eval_batch_size: int = 256
    seeds: tuple[int, ...] = (17, 29, 43)
    learning_rate: float = 0.003


def run_benchmark(config: RunConfig) -> dict:
    for name, value in (
        ("steps", config.steps),
        ("batch_size", config.batch_size),
        ("eval_examples_per_length", config.eval_examples_per_length),
        ("eval_batch_size", config.eval_batch_size),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 1:
            raise ValueError(f"{name} must be a positive integer")
    if not config.seeds or any(isinstance(seed, bool) or not isinstance(seed, int) for seed in config.seeds):
        raise ValueError("seeds must be a non-empty tuple of integers")
    if config.learning_rate <= 0:
        raise ValueError("learning_rate must be positive")

    reports = []
    model_factories = {
        "no_memory": NoMemoryRecallBaseline,
        "diagonal_scan": DiagonalScanRecallModel,
        "gru_control": GRURecallControl,
        "content_addressable": ContentAddressedRecallModel,
        "delta_rule": DeltaRuleRecallModel,
    }
    for seed in config.seeds:

            model = factory()
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=config.learning_rate, weight_decay=0.0,
            )
            train_generator = torch.Generator().manual_seed(seed + 100_003)
            start = time.perf_counter()
            recent_losses: list[float] = []
            model.train()
            for step in range(config.steps):
                write_count = TRAIN_WRITE_COUNTS[step % len(TRAIN_WRITE_COUNTS)]
                inputs, targets = make_recall_batch(
                    config.batch_size, write_count, generator=train_generator,
                )
                optimizer.zero_grad(set_to_none=True)
                logits = model(inputs)
                loss = F.cross_entropy(logits, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                recent_losses.append(float(loss.item()))
                if len(recent_losses) > 40:
                    recent_losses.pop(0)
            train_seconds = time.perf_counter() - start

            model_report = {
                "seed": seed,
                "model": model_name,
                "parameter_count": _parameter_count(model),
                "recurrent_state_elements_per_stream": _state_elements(model_name),
                "train_steps": config.steps,
                "train_examples": config.steps * config.batch_size,
                "train_seconds": train_seconds,
                "last_40_step_mean_loss_nats": sum(recent_losses) / len(recent_losses),
                "evaluation": {},
            }
            for write_count in EVAL_WRITE_COUNTS:
                eval_generator = torch.Generator().manual_seed(
                    seed * 1_000_003 + write_count * 10_007 + 9,
                )
                model_report["evaluation"][str(write_count)] = evaluate(
                    model,
                    write_count=write_count,
                    examples=config.eval_examples_per_length,
                    batch_size=config.eval_batch_size,
                    generator=eval_generator,
                )
            model_report["mean_accuracy_all_lengths"] = sum(
                row["accuracy"] for row in model_report["evaluation"].values()
            ) / len(EVAL_WRITE_COUNTS)
            model_report["mean_accuracy_8_to_12_writes"] = sum(
                model_report["evaluation"][str(count)]["accuracy"]
                for count in (8, 10, 12)
            ) / 3.0
            reports.append(model_report)

    grouped = {}
    for model_name in model_factories:
        rows = [item for item in reports if item["model"] == model_name]
        grouped[model_name] = {
            "mean_accuracy_all_lengths": sum(x["mean_accuracy_all_lengths"] for x in rows) / len(rows),
            "mean_accuracy_8_to_12_writes": sum(x["mean_accuracy_8_to_12_writes"] for x in rows) / len(rows),
            "parameter_count": rows[0]["parameter_count"],
            "recurrent_state_elements_per_stream": rows[0]["recurrent_state_elements_per_stream"],
        }
    return {
        "schema": "zhouyi-ai.classiang-associative-recall-benchmark-v1",
        "task": "fresh in-context key/value writes followed by one content query",
        "scenarios": {
            "unique_keys": "every key is written once; tests associative recall",
            "repeated_keys": "keys may repeat; query target is the last value written for that key",
        },
        "key_count": KEYS,
        "value_count": VALUES,
        "train_write_counts": list(TRAIN_WRITE_COUNTS),
        "eval_write_counts": list(EVAL_WRITE_COUNTS),
        "random_mappings_regenerated_per_batch": True,
        "compute_matching": "same optimizer steps and examples; not FLOP-matched",
        "config": asdict(config),
        "summary": grouped,
        "runs": reports,
        "interpretation_limit": (
            "Synthetic associative recall only. The GRU is a plain same-width control, "
            "not the complete repository #719 model. No natural-language or general-reasoning "
            "claim follows from this benchmark."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-examples-per-length", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--seeds", type=str, default="17,29,43")
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--output", type=Path, default=Path("artifacts/classiang-associative-recall/report.json"))
    args = parser.parse_args()

    seeds = tuple(int(value.strip()) for value in args.seeds.split(",") if value.strip())
    config = RunConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        eval_examples_per_length=args.eval_examples_per_length,
        eval_batch_size=args.eval_batch_size,
        seeds=seeds,
        learning_rate=args.learning_rate,
    )
    torch.set_num_threads(1)
    report = run_benchmark(config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"report_path={args.output}")


if __name__ == "__main__":
    main()    for seed in config.seeds:
        for scenario in SCENARIOS:
            repeated_keys = scenario == "repeated_keys"
            for model_name, factory in model_factories.items():
                torch.manual_seed(seed)
                model = factory()
                optimizer = torch.optim.AdamW(
                    model.parameters(), lr=config.learning_rate, weight_decay=0.0,
                )
                train_generator = torch.Generator().manual_seed(
                    seed + 100_003 + (1_000_009 if repeated_keys else 0),
                )
                start = time.perf_counter()
                recent_losses: list[float] = []
                model.train()
                for step in range(config.steps):
                    write_count = TRAIN_WRITE_COUNTS[step % len(TRAIN_WRITE_COUNTS)]
                    inputs, targets = make_recall_batch(
                        config.batch_size, write_count, generator=train_generator,
                        repeated_keys=repeated_keys,
                    )
                    optimizer.zero_grad(set_to_none=True)
                    logits = model(inputs)
                    loss = F.cross_entropy(logits, targets)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                    recent_losses.append(float(loss.item()))
                    if len(recent_losses) > 40:
                        recent_losses.pop(0)
                train_seconds = time.perf_counter() - start

                model_report = {
                    "seed": seed,
                    "scenario": scenario,
                    "model": model_name,
                    "parameter_count": _parameter_count(model),
                    "recurrent_state_elements_per_stream": _state_elements(model_name),
                    "train_steps": config.steps,
                    "train_examples": config.steps * config.batch_size,
                    "train_seconds": train_seconds,
                    "last_40_step_mean_loss_nats": sum(recent_losses) / len(recent_losses),
                    "evaluation": {},
                }
                for write_count in EVAL_WRITE_COUNTS:
                    eval_generator = torch.Generator().manual_seed(
                        seed * 1_000_003 + write_count * 10_007
                        + (9_000_001 if repeated_keys else 9),
                    )
                    model_report["evaluation"][str(write_count)] = evaluate(
                        model,
                        write_count=write_count,
                        examples=config.eval_examples_per_length,
                        batch_size=config.eval_batch_size,
                        generator=eval_generator,
                        repeated_keys=repeated_keys,
                    )
                model_report["mean_accuracy_all_lengths"] = sum(
                    row["accuracy"] for row in model_report["evaluation"].values()
                ) / len(EVAL_WRITE_COUNTS)
                model_report["mean_accuracy_8_to_12_writes"] = sum(
                    model_report["evaluation"][str(count)]["accuracy"]
                    for count in (8, 10, 12)
                ) / 3.0
                reports.append(model_report)

    grouped = {}
    for scenario in SCENARIOS:
        grouped[scenario] = {}
        for model_name in model_factories:
            rows = [
                item for item in reports
                if item["scenario"] == scenario and item["model"] == model_name
            ]
            grouped[scenario][model_name] = {
                "mean_accuracy_all_lengths": sum(x["mean_accuracy_all_lengths"] for x in rows) / len(rows),
                "mean_accuracy_8_to_12_writes": sum(x["mean_accuracy_8_to_12_writes"] for x in rows) / len(rows),
                "parameter_count": rows[0]["parameter_count"],
                "recurrent_state_elements_per_stream": rows[0]["recurrent_state_elements_per_stream"],
            }
    return {
        "schema": "zhouyi-ai.classiang-associative-recall-benchmark-v1",
        "task": "fresh in-context key/value writes followed by one content query",
        "key_count": KEYS,
        "value_count": VALUES,
        "train_write_counts": list(TRAIN_WRITE_COUNTS),
        "eval_write_counts": list(EVAL_WRITE_COUNTS),
        "random_mappings_regenerated_per_batch": True,
        "compute_matching": "same optimizer steps and examples; not FLOP-matched",
        "config": asdict(config),
        "summary": grouped,
        "runs": reports,
        "interpretation_limit": (
            "Synthetic associative recall only. The GRU is a plain same-width control, "
            "not the complete repository #719 model. No natural-language or general-reasoning "
            "claim follows from this benchmark."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--eval-examples-per-length", type=int, default=1024)
    parser.add_argument("--eval-batch-size", type=int, default=256)
    parser.add_argument("--seeds", type=str, default="17,29,43")
    parser.add_argument("--learning-rate", type=float, default=0.003)
    parser.add_argument("--output", type=Path, default=Path("artifacts/classiang-associative-recall/report.json"))
    args = parser.parse_args()

    seeds = tuple(int(value.strip()) for value in args.seeds.split(",") if value.strip())
    config = RunConfig(
        steps=args.steps,
        batch_size=args.batch_size,
        eval_examples_per_length=args.eval_examples_per_length,
        eval_batch_size=args.eval_batch_size,
        seeds=seeds,
        learning_rate=args.learning_rate,
    )
    torch.set_num_threads(1)
    report = run_benchmark(config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"report_path={args.output}")


if __name__ == "__main__":
    main()
