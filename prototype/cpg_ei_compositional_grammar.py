"""Few-shot held-out-family induction for XORs of two conjunctions.

This is an exact compositional-grammar diagnostic for targets of the form
(x_a AND x_b) XOR (x_c AND x_d), with four distinct variables. It is a
symbolic upper-bound baseline, not a learned neural composition model.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Sequence

from prototype.cpg_ei_compositional_ood import generate_compositional_corpus
from prototype.cpg_ei_heldout_family_protocol import build_heldout_family_protocol


Rule = tuple[tuple[int, int], tuple[int, int]]


def _canonical_rule(left: Sequence[int], right: Sequence[int]) -> Rule:
    first = tuple(sorted(int(x) for x in left))
    second = tuple(sorted(int(x) for x in right))
    if len(first) != 2 or len(second) != 2 or len(set(first + second)) != 4:
        raise ValueError("each composed rule must contain two disjoint variable pairs")
    return tuple(sorted((first, second)))  # type: ignore[return-value]


def enumerate_compositional_candidates(input_dim: int) -> tuple[Rule, ...]:
    """Enumerate every unordered pair-partition of four distinct variables."""
    if isinstance(input_dim, bool) or not isinstance(input_dim, int) or input_dim < 4:
        raise ValueError("input_dim must be an integer >= 4")
    candidates = set()
    for a, b, c, d in itertools.combinations(range(input_dim), 4):
        candidates.add(_canonical_rule((a, b), (c, d)))
        candidates.add(_canonical_rule((a, c), (b, d)))
        candidates.add(_canonical_rule((a, d), (b, c)))
    result = tuple(sorted(candidates))
    expected = 3 * (input_dim * (input_dim - 1) * (input_dim - 2) * (input_dim - 3) // 24)
    if len(result) != expected:
        raise AssertionError("compositional grammar candidate count is inconsistent")
    return result


def _state_index(state: Sequence[int]) -> int:
    return int("".join(str(int(bit)) for bit in state), 2)


def _truth_mask(rule: Rule, input_dim: int) -> int:
    (a, b), (c, d) = rule
    mask = 0
    for state in itertools.product((0, 1), repeat=input_dim):
        value = (state[a] & state[b]) ^ (state[c] & state[d])
        if value:
            mask |= 1 << _state_index(state)
    return mask


def _family_task_mapping(corpus: dict[str, Any]) -> dict[str, str]:
    grouped: dict[str, str] = {}
    for row in corpus["rows"]:
        family_id = row["family_id"]
        split = row["family_split"]
        previous = grouped.setdefault(family_id, split)
        if previous != split:
            raise ValueError("teacher family crosses family splits")
    mapping = {}
    for split in ("train", "development", "locked"):
        family_ids = sorted(fid for fid, value in grouped.items() if value == split)
        for index, family_id in enumerate(family_ids):
            mapping[f"{split}-task-{index:05d}"] = family_id
    return mapping


def _teacher_rule_map(corpus: dict[str, Any]) -> dict[str, tuple[Rule, ...]]:
    result = {}
    for teacher in corpus["teachers"]:
        result[teacher["family_id"]] = tuple(
            _canonical_rule(spec["left_support"], spec["right_support"])
            for spec in teacher["rules"]
        )
    return result


def _metrics(predictions: list[list[int]], targets: list[list[int]]) -> dict[str, float]:
    if not predictions or len(predictions) != len(targets):
        raise ValueError("predictions and targets must have matching non-empty rows")
    output_dim = len(targets[0])
    if any(len(row) != output_dim for row in targets + predictions):
        raise ValueError("prediction and target output widths must match")
    bit_total = len(targets) * output_dim
    bit_correct = sum(
        int(predictions[i][j] == targets[i][j])
        for i in range(len(targets)) for j in range(output_dim)
    )
    exact_correct = sum(
        int(tuple(predictions[i]) == tuple(targets[i]))
        for i in range(len(targets))
    )
    return {
        "bit_accuracy": bit_correct / bit_total,
        "exact_state_accuracy": exact_correct / len(targets),
    }


def _predict_episode(
    episode: dict[str, Any],
    evaluator_targets: dict[str, Any],
    *,
    family_id: str,
    candidates: tuple[Rule, ...],
    candidate_masks: tuple[int, ...],
    teacher_rules: dict[str, tuple[Rule, ...]],
    input_dim: int,
) -> dict[str, Any]:
    support = episode["support"]
    query_states = episode["query_states"]
    query_targets = evaluator_targets["query_targets"]
    if len(query_states) != len(query_targets):
        raise ValueError("query states and evaluator targets must have equal lengths")
    if not support:
        raise ValueError("few-shot support set cannot be empty")
    output_dim = len(support[0]["target"])
    if len(teacher_rules[family_id]) != output_dim:
        raise ValueError("teacher rule count does not match support output width")

    support_mask = 0
    target_masks = [0] * output_dim
    positive_counts = [0] * output_dim
    for row in support:
        support_mask |= 1 << _state_index(row["state"])
        for output_index, label in enumerate(row["target"]):
            if label:
                target_masks[output_index] |= 1 << _state_index(row["state"])
                positive_counts[output_index] += 1

    selected_rules: list[Rule] = []
    selected_masks: list[int] = []
    tie_counts = []
    for output_index in range(output_dim):
        scores = [
            ((candidate_mask ^ target_masks[output_index]) & support_mask).bit_count()
            for candidate_mask in candidate_masks
        ]
        best_error = min(scores)
        finalists = [i for i, score in enumerate(scores) if score == best_error]
        selected_index = finalists[0]
        selected_rules.append(candidates[selected_index])
        selected_masks.append(candidate_masks[selected_index])
        tie_counts.append(len(finalists))

    query_indices = [_state_index(state) for state in query_states]
    symbolic_predictions = [
        [
            (selected_masks[output_index] >> state_index) & 1
            for output_index in range(output_dim)
        ]
        for state_index in query_indices
    ]
    majority_predictions = [
        [
            int(positive_counts[output_index] * 2 > len(support))
            for output_index in range(output_dim)
        ]
        for _ in query_states
    ]

    truth_rules = teacher_rules[family_id]
    exact_rule_count = sum(
        int(selected == truth) for selected, truth in zip(selected_rules, truth_rules)
    )
    exact_function_count = sum(
        int(selected_mask == _truth_mask(truth_rule, input_dim))
        for selected_mask, truth_rule in zip(selected_masks, truth_rules)
    )
    selection_payload = [
        {
            "left": list(rule[0]),
            "right": list(rule[1]),
        }
        for rule in selected_rules
    ]
    return {
        "task_id": episode["task_id"],
        "family_id": family_id,
        "symbolic": _metrics(symbolic_predictions, query_targets),
        "majority": _metrics(majority_predictions, query_targets),
        "mean_candidate_tie_count": sum(tie_counts) / len(tie_counts),
        "exact_teacher_rule_recovery_rate": exact_rule_count / output_dim,
        "exact_teacher_function_recovery_rate": exact_function_count / output_dim,
        "selected_rule_digest": hashlib.sha256(json.dumps(
            selection_payload, sort_keys=True, separators=(",", ":"),
        ).encode("utf-8")).hexdigest(),
    }


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return {"families": 0}
    summary: dict[str, Any] = {"families": len(rows)}
    for method in ("symbolic", "majority"):
        for metric in ("bit_accuracy", "exact_state_accuracy"):
            values = [row[method][metric] for row in rows]
            summary[f"{method}_{metric}"] = {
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
        summary[metric] = statistics.mean(row[metric] for row in rows)
    return summary


def evaluate_protocol_views(
    corpus: dict[str, Any],
    protocol: dict[str, Any],
    candidates: tuple[Rule, ...],
    candidate_masks: tuple[int, ...],
    input_dim: int,
) -> dict[str, Any]:
    learner = protocol["learner_view"]
    evaluator = protocol["evaluator_view"]
    task_to_family = _family_task_mapping(corpus)
    teacher_rules = _teacher_rule_map(corpus)
    results = {}

    for split, episode_key, target_key in (
        ("validation", "validation_episodes", "validation_query_targets"),
        ("test", "test_episodes", "test_query_targets"),
    ):
        target_by_id = {
            row["task_id"]: row for row in evaluator[target_key]
        }
        family_rows = []
        for episode in learner[episode_key]:
            task_id = episode["task_id"]
            family_id = task_to_family[task_id]
            family_rows.append(_predict_episode(
                episode,
                target_by_id[task_id],
                family_id=family_id,
                candidates=candidates,
                candidate_masks=candidate_masks,
                teacher_rules=teacher_rules,
                input_dim=input_dim,
            ))
        digest_payload = [
            (row["task_id"], row["selected_rule_digest"])
            for row in family_rows
        ]
        results[split] = {
            "summary": _summarize(family_rows),
            "selection_digest": hashlib.sha256(json.dumps(
                digest_payload, separators=(",", ":"),
            ).encode("utf-8")).hexdigest(),
            "family_results": family_rows,
        }
    return results


def run_fewshot_composition_benchmark(
    *,
    family_count: int = 1600,
    input_dim: int = 6,
    output_dim: int = 4,
    seeds: tuple[int, ...] = (20261114, 20261115, 20261116),
    support_sizes: tuple[int, ...] = (8, 16, 32),
) -> dict[str, Any]:
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("seeds must be non-empty and unique")
    if not support_sizes or len(set(support_sizes)) != len(support_sizes):
        raise ValueError("support_sizes must be non-empty and unique")
    if any(
        isinstance(value, bool) or not isinstance(value, int) or value < 1
        for value in support_sizes
    ):
        raise ValueError("support sizes must be positive integers")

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
            started = time.perf_counter()
            protocol = build_heldout_family_protocol(
                corpus, support_size=support_size, seed=seed + 1,
            )
            evaluated = evaluate_protocol_views(
                corpus, protocol, candidates, candidate_masks, input_dim,
            )
            all_results.append({
                "seed": seed,
                "corpus_sha256": corpus["manifest"]["corpus_sha256"],
                "support_size": support_size,
                "candidate_count": len(candidates),
                "family_split_counts": corpus["manifest"]["family_split_counts"],
                "evaluation_wall_seconds": time.perf_counter() - started,
                "validation": evaluated["validation"],
                "test": evaluated["test"],
            })

    aggregate_results = []
    for support_size in support_sizes:
        for split in ("validation", "test"):
            selected = [
                row for row in all_results if row["support_size"] == support_size
            ]
            aggregate = {"support_size": support_size, "split": split}
            for method in ("symbolic", "majority"):
                aggregate[method] = {}
                for metric in ("bit_accuracy", "exact_state_accuracy"):
                    values = [
                        family[method][metric]
                        for row in selected
                        for family in row[split]["family_results"]
                    ]
                    aggregate[method][metric] = {
                        "families_across_seeds": len(values),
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
                aggregate[metric] = statistics.mean(
                    row[split]["summary"][metric] for row in selected
                )
            aggregate_results.append(aggregate)

    return {
        "benchmark_id": "zhouyi-cpg-ei-heldout-family-compositional-grammar-v1",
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
            "timing_scope": "protocol construction and support-only candidate selection plus query evaluation; corpus generation and candidate precomputation excluded",
        },
        "protocol": (
            "Disjoint train/validation/test teacher families. Each held-out family "
            "provides only a bounded support set; query labels remain in a separate "
            "evaluator view. Support samples are nested for a fixed seed. The exact "
            "compositional grammar is an oracle-style symbolic baseline, not a learned model."
        ),
        "candidate_selection": (
            "Minimum support-state error over all disjoint pairings of four input "
            "variables; deterministic canonical order breaks ties. Validation/test "
            "query labels are never used to select a rule."
        ),
        "claim_boundary": (
            "Finite compositional Boolean grammar few-shot induction on synthetic "
            "held-out teacher families. The candidate grammar matches the declared "
            "teacher generator; this is a structured symbolic ceiling, not neural "
            "meta-learning, open-world relation discovery, Yi-Xue understanding, "
            "or natural-language reasoning."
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
    parser.add_argument("--support-sizes", type=int, nargs="+", default=[8, 16, 32])
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    report = run_fewshot_composition_benchmark(
        family_count=args.families,
        input_dim=args.input_dim,
        output_dim=args.output_dim,
        seeds=tuple(args.seeds),
        support_sizes=tuple(args.support_sizes),
    )
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["aggregate_results"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
