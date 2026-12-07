"""Compare rank-first active GF(2) queries with randomized query order.

The control reuses the 10-bit mixed-operator corpus and reads only train and
development labels. Random permutations are repeated with independent query
order seeds; locked labels are never accessed.
"""
from __future__ import annotations

import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from prototype.cpg_ei_active_anf import _feature_row
from prototype.cpg_ei_anf_identifiability import _state_mask
from prototype.cpg_ei_degree_bounded_anf import degree_bounded_basis
from prototype.cpg_ei_mixed_operator_data import generate_mixed_corpus

QUERY_BUDGETS = (32, 64, 128, 192, 256)


class _FeatureSpace:
    """Incremental row-echelon system over GF(2)."""

    def __init__(self, width: int) -> None:
        self.width = width
        self.rows: dict[int, int] = {}
        self.rhs: dict[int, int] = {}
        self.inconsistent = False

    @property
    def rank(self) -> int:
        return len(self.rows)

    @property
    def nullity(self) -> int:
        return self.width - self.rank

    def is_independent(self, feature: int) -> bool:
        row = int(feature)
        while row:
            pivot = (row & -row).bit_length() - 1
            if pivot not in self.rows:
                return True
            row ^= self.rows[pivot]
        return False

    def add(self, feature: int, target: int) -> bool:
        row, value = int(feature), int(target)
        while row:
            pivot = (row & -row).bit_length() - 1
            if pivot in self.rows:
                row ^= self.rows[pivot]
                value ^= self.rhs[pivot]
            else:
                self.rows[pivot] = row
                self.rhs[pivot] = value
                return True
        if value:
            self.inconsistent = True
            return False
        return True


def _snapshot(space: _FeatureSpace, queries: int) -> dict:
    return {
        "queries": queries,
        "rank": space.rank,
        "nullity": None if space.inconsistent else space.nullity,
        "rejected": space.inconsistent,
        "full_rank": not space.inconsistent and space.nullity == 0,
    }


def _run_one_policy(
    train_rows: list[dict],
    development_rows: list[dict],
    feature_cache: dict[tuple[int, ...], int],
    *,
    width: int,
    policy: str,
    query_seed: int | None,
) -> dict:
    space = _FeatureSpace(width)
    for row in train_rows:
        if not space.add(feature_cache[tuple(row["state"])], row["target"]):
            return {
                "status": "model_class_rejected_on_train",
                "queries": 0,
                "initial_rank": space.rank,
                "final_rank": space.rank,
                "final_nullity": None,
                "independent_queries": 0,
                "validation_queries": 0,
                "budget_curve": {str(b): _snapshot(space, 0) for b in QUERY_BUDGETS},
            }

    initial_rank = space.rank
    pool = sorted(development_rows, key=lambda row: _state_mask(row["state"]))
    if policy == "random":
        if query_seed is None:
            raise ValueError("random policy requires query_seed")
        random.Random(query_seed).shuffle(pool)
    elif policy != "rank_first":
        raise ValueError("policy must be rank_first or random")

    queries = independent_queries = validation_queries = 0
    rank_exhausted = False
    budget_curve: dict[str, dict] = {}

    while pool:
        if policy == "rank_first" and not rank_exhausted:
            selected_index = next(
                (
                    index for index, row in enumerate(pool)
                    if space.is_independent(feature_cache[tuple(row["state"])])
                ),
                None,
            )
            if selected_index is None:
                # The span can only grow; if no remaining row is independent
                # now, no later consistent query can make one independent.
                rank_exhausted = True
                selected_index = 0
        else:
            selected_index = 0

        row = pool.pop(selected_index)
        feature = feature_cache[tuple(row["state"])]
        independent = space.is_independent(feature)
        consistent = space.add(feature, row["target"])
        queries += 1
        if independent:
            independent_queries += 1
        else:
            validation_queries += 1

        if queries in QUERY_BUDGETS:
            budget_curve[str(queries)] = _snapshot(space, queries)
        if not consistent:
            break

    if space.inconsistent:
        status = "model_class_rejected_on_development"
    elif space.nullity == 0:
        status = "identified_and_development_validated"
    else:
        status = "ambiguous_after_development_pool"

    for budget in QUERY_BUDGETS:
        key = str(budget)
        if key not in budget_curve:
            budget_curve[key] = _snapshot(space, queries)

    return {
        "status": status,
        "queries": queries,
        "initial_rank": initial_rank,
        "final_rank": space.rank,
        "final_nullity": None if space.inconsistent else space.nullity,
        "independent_queries": independent_queries,
        "validation_queries": validation_queries,
        "budget_curve": budget_curve,
    }


def _summarize(results: list[dict]) -> dict:
    if not results:
        raise ValueError("cannot summarize an empty result set")
    statuses = Counter(row["status"] for row in results)
    consistent = [row for row in results if row["final_nullity"] is not None]
    curve = {}
    for budget in QUERY_BUDGETS:
        rows = [row["budget_curve"][str(budget)] for row in results]
        consistent_at_budget = [item for item in rows if item["nullity"] is not None]
        curve[str(budget)] = {
            "mean_rank": sum(item["rank"] for item in rows) / len(rows),
            "mean_nullity_if_consistent": (
                sum(item["nullity"] for item in consistent_at_budget)
                / max(1, len(consistent_at_budget))
            ),
            "rejection_rate": sum(item["rejected"] for item in rows) / len(rows),
            "full_rank_rate": sum(item["full_rank"] for item in rows) / len(rows),
        }
    return {
        "systems": len(results),
        "status_counts": dict(sorted(statuses.items())),
        "mean_queries_to_terminal": sum(row["queries"] for row in results) / len(results),
        "mean_initial_rank": sum(row["initial_rank"] for row in results) / len(results),
        "mean_final_rank": sum(row["final_rank"] for row in results) / len(results),
        "mean_final_nullity_if_consistent": (
            sum(row["final_nullity"] for row in consistent) / max(1, len(consistent))
        ),
        "mean_independent_queries": (
            sum(row["independent_queries"] for row in results) / len(results)
        ),
        "mean_validation_queries": (
            sum(row["validation_queries"] for row in results) / len(results)
        ),
        "development_rejection_rate": (
            statuses.get("model_class_rejected_on_development", 0) / len(results)
        ),
        "identified_and_validated_rate": (
            statuses.get("identified_and_development_validated", 0) / len(results)
        ),
        "budget_curve": curve,
    }


def run_query_policy_control(
    corpus: dict,
    *,
    degree: int = 5,
    query_order_seeds: tuple[int, ...] = (11, 23, 37, 53, 71),
) -> dict:
    """Run matched rank-first and randomized query policies on train/dev only."""
    if isinstance(degree, bool) or not isinstance(degree, int) or degree < 0:
        raise ValueError("degree must be a non-negative integer")
    seeds = tuple(query_order_seeds)
    if not seeds or any(isinstance(x, bool) or not isinstance(x, int) for x in seeds):
        raise ValueError("query_order_seeds must contain integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("query_order_seeds must be unique")

    manifest = corpus["manifest"]
    input_dim, output_dim = manifest["input_dim"], manifest["output_dim"]
    basis = degree_bounded_basis(input_dim, degree)
    grouped: dict[str, list[dict]] = defaultdict(list)
    for row in corpus["rows"]:
        if row["state_split"] in ("train", "development"):
            grouped[row["family_id"]].append(row)

    states = {
        tuple(row["state"])
        for rows in grouped.values()
        for row in rows
    }
    feature_cache = {state: _feature_row(state, basis) for state in states}

    active_results = []
    random_results_by_seed = {seed: [] for seed in seeds}
    for family_index, family_id in enumerate(sorted(grouped)):
        rows = grouped[family_id]
        train_rows = [row for row in rows if row["state_split"] == "train"]
        dev_rows = [row for row in rows if row["state_split"] == "development"]
        for output_index in range(output_dim):
            train = [
                {"state": row["state"], "target": row["target"][output_index]}
                for row in train_rows
            ]
            development = [
                {"state": row["state"], "target": row["target"][output_index]}
                for row in dev_rows
            ]
            active = _run_one_policy(
                train, development, feature_cache,
                width=len(basis), policy="rank_first", query_seed=None,
            )
            active_results.append({
                "family_id": family_id,
                "output_index": output_index,
                "policy": "rank_first",
                **active,
            })
            for seed in seeds:
                stable_seed = (
                    int(seed) * 1_000_003
                    + family_index * 10_007
                    + output_index * 101
                )
                random_result = _run_one_policy(
                    train, development, feature_cache,
                    width=len(basis), policy="random",
                    query_seed=stable_seed,
                )
                random_results_by_seed[seed].append({
                    "family_id": family_id,
                    "output_index": output_index,
                    "policy": "random",
                    "query_seed": seed,
                    **random_result,
                })

    random_results = [
        row for seed in seeds for row in random_results_by_seed[seed]
    ]
    return {
        "benchmark_id": "zhouyi-cpg-ei-active-anf-query-policy-control-v1",
        "dataset_id": manifest["dataset_id"],
        "corpus_sha256": manifest["corpus_sha256"],
        "protocol": {
            "dataset_seed": manifest["seed"],
            "families": manifest["family_count"],
            "input_dim": input_dim,
            "output_dim": output_dim,
            "degree": degree,
            "basis_size": len(basis),
            "training_states_per_family": manifest["state_split_per_family"]["train"],
            "development_queries_per_family": manifest["state_split_per_family"]["development"],
            "locked_states_per_family": manifest["state_split_per_family"]["locked"],
            "locked_labels_read": False,
            "query_budgets": list(QUERY_BUDGETS),
            "rank_first_policy": (
                "Choose the first remaining development row that increases GF(2) "
                "rank; after none remain, query the rest in state-mask order."
            ),
            "random_policy": (
                "Shuffle the same development pool without replacement; stop at "
                "the first inconsistent dependent equation or after the full pool."
            ),
            "query_order_seeds": list(seeds),
            "comparison_scope": (
                "Matched within-family query-order control on one fixed synthetic "
                "corpus. Query-order replicates are not independent corpus seeds."
            ),
        },
        "policy_summaries": {
            "rank_first": _summarize(active_results),
            "random_all_replicates": _summarize(random_results),
        },
        "random_seed_summaries": {
            str(seed): _summarize(random_results_by_seed[seed]) for seed in seeds
        },
        "results": active_results + random_results,
        "claim_boundary": (
            "Synthetic finite Boolean ANF query-policy control on one declared "
            "corpus. It does not establish open-world rule induction, natural-"
            "language reasoning, or generalization across independently generated datasets."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", type=int, default=64)
    parser.add_argument("--input-dim", type=int, default=10)
    parser.add_argument("--output-dim", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--degree", type=int, default=5)
    parser.add_argument(
        "--query-order-seeds", type=int, nargs="+",
        default=[11, 23, 37, 53, 71],
    )
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    corpus = generate_mixed_corpus(
        family_count=args.families,
        input_dim=args.input_dim,
        output_dim=args.output_dim,
        seed=args.seed,
    )
    report = run_query_policy_control(
        corpus, degree=args.degree,
        query_order_seeds=tuple(args.query_order_seeds),
    )
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(report["policy_summaries"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
