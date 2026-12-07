"""Noise-robust held-out-family few-shot induction for XOR-of-ANDs rules.

Only labels in each learner support set are corrupted. Validation/test query
labels stay in the separate evaluator view and are never used for selection.
The exact compositional grammar remains an oracle-style symbolic ceiling.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import statistics
from pathlib import Path
from typing import Any

from prototype.cpg_ei_compositional_grammar import (
    _family_task_mapping,
    _truth_mask,
    _metrics,
    _summarize,
    _teacher_rule_map,
    enumerate_compositional_candidates,
    evaluate_protocol_views,
)
from prototype.cpg_ei_compositional_ood import generate_compositional_corpus
from prototype.cpg_ei_heldout_family_protocol import build_heldout_family_protocol


def _stable_task_seed(seed: int, task_id: str) -> int:
    digest = hashlib.sha256(f"{seed}:{task_id}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def apply_support_label_noise(
    protocol: dict[str, Any],
    *,
    noise_rate: float,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deep-copy a protocol and flip support labels only.

    A fixed per-task random stream makes noise nested with support size:
    increasing a support from k to m preserves the first k corruption decisions.
    """
    if isinstance(noise_rate, bool) or not isinstance(noise_rate, (int, float)):
        raise ValueError("noise_rate must be a finite value in [0, 1]")
    if not math.isfinite(noise_rate) or not 0.0 <= noise_rate <= 1.0:
        raise ValueError("noise_rate must be a finite value in [0, 1]")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    result = copy.deepcopy(protocol)
    totals = {
        split: {"flips": 0, "bits": 0}
        for split in ("meta_train", "validation", "test")
    }
    for split, key in (
        ("meta_train", "meta_train_episodes"),
        ("validation", "validation_episodes"),
        ("test", "test_episodes"),
    ):
        for episode in result["learner_view"][key]:
            rng = random.Random(_stable_task_seed(seed, episode["task_id"]))
            for row in episode["support"]:
                for output_index, target in enumerate(row["target"]):
                    totals[split]["bits"] += 1
                    if rng.random() < float(noise_rate):
                        row["target"][output_index] = 1 - int(target)
                        totals[split]["flips"] += 1

    summary = {
        split: {
            **counts,
            "observed_noise_rate": counts["flips"] / max(1, counts["bits"]),
        }
        for split, counts in totals.items()
    }
    return result, {
        "requested_noise_rate": float(noise_rate),
        "seed": seed,
        "support_label_flips": summary,
        "query_labels_mutated": False,
    }


def _aggregate(rows: list[dict], split: str) -> dict[str, Any]:
    if not rows:
        return {"families_across_seeds": 0}
    result: dict[str, Any] = {
        "families_across_seeds": len(rows),
    }
    for method in ("symbolic", "majority"):
        for metric in ("bit_accuracy", "exact_state_accuracy"):
            values = [row[method][metric] for row in rows]
            result[f"{method}_{metric}"] = {
                "mean": statistics.mean(values),
                "sample_std": statistics.stdev(values) if len(values) > 1 else 0.0,
                "median": statistics.median(values),
                "worst_family": min(values),
            }
    for metric in (
        "mean_candidate_tie_count",
        "exact_teacher_rule_recovery_rate",
        "exact_teacher_function_recovery_rate",
    ):
        result[metric] = statistics.mean(row[metric] for row in rows)
    return result


def run_noisy_support_benchmark(
    *,
    family_count: int = 1600,
    input_dim: int = 6,
    output_dim: int = 4,
    seeds: tuple[int, ...] = (20261114, 20261115, 20261116),
    support_sizes: tuple[int, ...] = (16, 32),
    noise_rates: tuple[float, ...] = (0.0, 0.05, 0.10, 0.20),
) -> dict[str, Any]:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    if not support_sizes or len(set(support_sizes)) != len(support_sizes):
        raise ValueError("support_sizes must be non-empty and unique")
    if not noise_rates or len(set(noise_rates)) != len(noise_rates):
        raise ValueError("noise_rates must be non-empty and unique")
    if any(isinstance(x, bool) or not isinstance(x, int) or x < 1 for x in support_sizes):
        raise ValueError("support sizes must be positive integers")
    for rate in noise_rates:
        if isinstance(rate, bool) or not isinstance(rate, (int, float)) or not math.isfinite(rate) or not 0 <= rate <= 1:
            raise ValueError("noise rates must be finite values in [0, 1]")

    candidates = enumerate_compositional_candidates(input_dim)
    candidate_masks = tuple(_truth_mask(rule, input_dim) for rule in candidates)
    if len(set(candidate_masks)) != len(candidate_masks):
        raise AssertionError("compositional grammar contains duplicate truth functions")

    all_results = []
    for seed in seeds:
        corpus = generate_compositional_corpus(
            family_count=family_count,
            input_dim=input_dim,
            output_dim=output_dim,
            seed=seed,
        )
        for support_size in support_sizes:
            clean_protocol = build_heldout_family_protocol(
                corpus, support_size=support_size, seed=seed + 1,
            )
            for noise_rate in noise_rates:
                noisy_protocol, noise_summary = apply_support_label_noise(
                    clean_protocol,
                    noise_rate=noise_rate,
                    seed=seed + 2_026_120_7,
                )
                evaluated = evaluate_protocol_views(
                    corpus, noisy_protocol, candidates, candidate_masks, input_dim,
                )
                all_results.append({
                    "seed": seed,
                    "corpus_sha256": corpus["manifest"]["corpus_sha256"],
                    "family_split_counts": corpus["manifest"]["family_split_counts"],
                    "support_size": support_size,
                    "noise": noise_summary,
                    "validation": evaluated["validation"],
                    "test": evaluated["test"],
                })

    aggregate_results = []
    for support_size in support_sizes:
        for noise_rate in noise_rates:
            selected = [
                row for row in all_results
                if row["support_size"] == support_size
                and row["noise"]["requested_noise_rate"] == float(noise_rate)
            ]
            for split in ("validation", "test"):
                family_rows = [
                    family
                    for row in selected
                    for family in row[split]["family_results"]
                ]
                aggregate_results.append({
                    "support_size": support_size,
                    "requested_noise_rate": float(noise_rate),
                    "split": split,
                    "methods": _aggregate(family_rows, split),
                    "mean_observed_support_noise_rate": statistics.mean(
                        row["noise"]["support_label_flips"][split]["observed_noise_rate"]
                        for row in selected
                    ),
                })

    return {
        "benchmark_id": "zhouyi-cpg-ei-heldout-compositional-grammar-noisy-support-v1",
        "dataset": {
            "family_count_per_seed": family_count,
            "total_teacher_families_across_seeds": family_count * len(seeds),
            "input_dim": input_dim,
            "output_dim": output_dim,
            "states_per_family": 2 ** input_dim,
            "target_function": "(x_a AND x_b) XOR (x_c AND x_d), four distinct variables",
            "candidate_count": len(candidates),
            "seeds": list(seeds),
            "support_sizes": list(support_sizes),
            "noise_rates": [float(x) for x in noise_rates],
        },
        "protocol": (
            "Disjoint train/validation/test teacher families. Only support labels "
            "are independently flipped; validation/test query targets remain in "
            "the evaluator view. Noise draws are deterministic per task and nested "
            "across support sizes. Query labels are never used to select candidates."
        ),
        "candidate_selection": (
            "Minimum error over all 45 unordered pairings of four distinct variables; "
            "deterministic canonical candidate order breaks ties."
        ),
        "claim_boundary": (
            "Synthetic noisy-support few-shot rule recovery for a target-matched "
            "finite XOR-of-ANDs grammar. This is a symbolic upper bound, not a learned "
            "neural composition model, open-world discovery or language reasoning."
        ),
        "results": all_results,
        "aggregate_results": aggregate_results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", type=int, default=1600)
    parser.add_argument("--input-dim", type=int, default=6)
    parser.add_argument("--output-dim", type=int, default=4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[20261114, 20261115, 20261116])
    parser.add_argument("--support-sizes", type=int, nargs="+", default=[16, 32])
    parser.add_argument("--noise-rates", type=float, nargs="+", default=[0, 0.05, 0.10, 0.20])
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    report = run_noisy_support_benchmark(
        family_count=args.families,
        input_dim=args.input_dim,
        output_dim=args.output_dim,
        seeds=tuple(args.seeds),
        support_sizes=tuple(args.support_sizes),
        noise_rates=tuple(args.noise_rates),
    )
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["aggregate_results"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
