"""Active GF(2) identification for degree-bounded Boolean ANF models."""
from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from prototype.cpg_ei_degree_bounded_anf import degree_bounded_basis
from prototype.cpg_ei_mixed_operator_data import generate_mixed_corpus
from prototype.cpg_ei_anf_identifiability import _state_mask


def _feature_row(state, basis):
    mask = _state_mask(state)
    row = 0
    for column, monomial in enumerate(basis):
        if (monomial & mask) == monomial:
            row |= 1 << column
    return row


class _AffineGF2Space:
    """Incremental row-echelon system for A x = b over GF(2)."""

    def __init__(self, width, observations, basis):
        self.width = width
        self.rows = {}
        self.rhs = {}
        self.inconsistent = False
        for state, target in observations:
            if not self.add(_feature_row(state, basis), int(target)):
                if self.inconsistent:
                    break

    def is_independent(self, row):
        row = int(row)
        while row:
            pivot = (row & -row).bit_length() - 1
            if pivot not in self.rows:
                return True
            row ^= self.rows[pivot]
        return False

    def add(self, row, target):
        row = int(row)
        target = int(target)
        while row:
            pivot = (row & -row).bit_length() - 1
            if pivot in self.rows:
                row ^= self.rows[pivot]
                target ^= self.rhs[pivot]
            else:
                self.rows[pivot] = row
                self.rhs[pivot] = target
                return True
        if target:
            self.inconsistent = True
            return False
        return False

    @property
    def rank(self):
        return len(self.rows)

    @property
    def nullity(self):
        return self.width - self.rank


def identify_one_output(train_rows, development_rows, basis, *, max_queries=None):
    """Choose rank-increasing queries first, then falsify the fitted model."""
    width = len(basis)
    space = _AffineGF2Space(
        width,
        [(row["state"], row["target"]) for row in train_rows],
        basis,
    )
    if space.inconsistent:
        return {
            "status": "model_class_rejected_on_train",
            "queries": 0, "initial_rank": space.rank,
            "final_rank": space.rank, "final_nullity": None,
            "independent_queries": 0, "validation_queries": 0,
        }

    pool = sorted(development_rows, key=lambda row: _state_mask(row["state"]))
    initial_rank = space.rank
    independent_queries = 0
    validation_queries = 0
    used = 0
    budget = len(pool) if max_queries is None else min(max_queries, len(pool))

    while used < budget:
        selected_index = None
        selected_feature = None
        # Independent rows yield exactly 1 bit under a uniform affine solution space.
        for index, row in enumerate(pool):
            if row is not None:
                feature = _feature_row(row["state"], basis)
                if space.is_independent(feature):
                    selected_index, selected_feature = index, feature
                    break
        # Once no independent query remains, use the pool to falsify the class.
        if selected_index is None:
            selected_index = next((i for i, row in enumerate(pool) if row is not None), None)
            if selected_index is None:
                break
            selected_feature = _feature_row(pool[selected_index]["state"], basis)

        row = pool[selected_index]
        pool[selected_index] = None
        used += 1
        independent = space.add(selected_feature, row["target"])
        if independent:
            independent_queries += 1
        else:
            validation_queries += 1
        if space.inconsistent:
            return {
                "status": "model_class_rejected_on_development",
                "queries": used, "initial_rank": initial_rank,
                "final_rank": space.rank, "final_nullity": None,
                "independent_queries": independent_queries,
                "validation_queries": validation_queries,
            }

    remaining = sum(row is not None for row in pool)
    if remaining:
        status = "budget_exhausted"
    elif space.nullity == 0:
        status = "identified_and_development_validated"
    else:
        status = "ambiguous_after_development_pool"
    return {
        "status": status, "queries": used,
        "initial_rank": initial_rank, "final_rank": space.rank,
        "final_nullity": space.nullity,
        "independent_queries": independent_queries,
        "validation_queries": validation_queries,
    }


def run_active_anf_identification(corpus, degrees=(3, 4, 5), *, max_queries=None):
    """Run per-family/output active identification using train + dev only."""
    manifest = corpus["manifest"]
    input_dim = manifest["input_dim"]
    grouped = defaultdict(list)
    for row in corpus["rows"]:
        if row["state_split"] in ("train", "development"):
            grouped[row["family_id"]].append(row)

    summaries = []
    details = []
    for degree in degrees:
        basis = degree_bounded_basis(input_dim, degree)
        results = []
        for family_id in sorted(grouped):
            rows = grouped[family_id]
            train = [row for row in rows if row["state_split"] == "train"]
            development = [row for row in rows if row["state_split"] == "development"]
            for output_index in range(manifest["output_dim"]):
                train_output = [
                    {"state": row["state"], "target": row["target"][output_index]}
                    for row in train
                ]
                dev_output = [
                    {"state": row["state"], "target": row["target"][output_index]}
                    for row in development
                ]
                result = identify_one_output(
                    train_output, dev_output, basis, max_queries=max_queries
                )
                result.update({
                    "family_id": family_id,
                    "output_index": output_index,
                    "max_degree": degree,
                    "basis_size": len(basis),
                })
                results.append(result)
        counts = Counter(item["status"] for item in results)
        finite_nullities = [x["final_nullity"] for x in results if x["final_nullity"] is not None]
        summaries.append({
            "max_degree": degree,
            "basis_size": len(basis),
            "output_systems": len(results),
            "status_counts": dict(sorted(counts.items())),
            "mean_development_queries": sum(x["queries"] for x in results) / len(results),
            "mean_independent_queries": sum(x["independent_queries"] for x in results) / len(results),
            "mean_final_nullity": sum(finite_nullities) / len(finite_nullities) if finite_nullities else None,
        })
        details.extend(results)

    return {
        "benchmark_id": "zhouyi-cpg-ei-active-anf-identification-v1",
        "dataset_id": manifest["dataset_id"],
        "corpus_sha256": manifest["corpus_sha256"],
        "protocol": {
            "seed": manifest["seed"],
            "families": manifest["family_count"],
            "input_dim": input_dim,
            "output_dim": manifest["output_dim"],
            "training_states_per_family": manifest["state_split_per_family"]["train"],
            "active_development_pool_per_family": manifest["state_split_per_family"]["development"],
            "locked_states_per_family": manifest["state_split_per_family"]["locked"],
            "locked_labels_read": False,
            "degrees": list(degrees),
            "query_policy": "rank-increasing GF(2) queries first (1 bit under affine version space), deterministic state-mask tie-break; remaining development queries validate/falsify",
            "max_queries_per_output": max_queries,
        },
        "degree_summaries": summaries,
        "results": details,
        "claim_boundary": (
            "Finite synthetic Boolean ANF active identification using training observations "
            "and adaptively revealed development labels only. Locked labels are not read. "
            "This does not establish cross-family transfer, causal discovery, Yi-Xue "
            "understanding, natural-language reasoning, or open-world rule discovery."
        ),
    }


def write_json_report(report, path):
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", type=int, default=64)
    parser.add_argument("--input-dim", type=int, default=8)
    parser.add_argument("--output-dim", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--degrees", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    corpus = generate_mixed_corpus(
        family_count=args.families, input_dim=args.input_dim,
        output_dim=args.output_dim, seed=args.seed,
    )
    report = run_active_anf_identification(
        corpus, tuple(args.degrees), max_queries=args.max_queries
    )
    write_json_report(report, args.json)
    print(json.dumps(report["degree_summaries"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
