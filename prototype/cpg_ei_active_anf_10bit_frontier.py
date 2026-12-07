"""Measure the degree-5 active-identification frontier with a 10-bit state space."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from prototype.cpg_ei_active_anf import run_active_anf_identification
from prototype.cpg_ei_mixed_operator_data import generate_mixed_corpus


def run_frontier(*, families=64, input_dim=10, output_dim=8, seed=20261114, degrees=(3, 4, 5)):
    corpus = generate_mixed_corpus(
        family_count=families, input_dim=input_dim,
        output_dim=output_dim, seed=seed,
    )
    report = run_active_anf_identification(corpus, degrees=tuple(degrees))
    report["benchmark_id"] = "zhouyi-cpg-ei-active-anf-frontier-10bit-v1"
    report["protocol"]["frontier_design"] = {
        "motivation": "The 9-bit d=5 frontier identified 364/512 systems but left 104 ambiguous after using almost all 128 development queries. This 10-bit design increases both training rank capacity and the active query budget.",
        "input_dim": input_dim,
        "states_per_family": 1 << input_dim,
        "train_states_per_family": corpus["manifest"]["state_split_per_family"]["train"],
        "development_queries_per_family": corpus["manifest"]["state_split_per_family"]["development"],
        "locked_states_per_family": corpus["manifest"]["state_split_per_family"]["locked"],
        "degree_5_basis_size": sum(
            1 for mask in range(1 << input_dim) if mask.bit_count() <= 5
        ),
        "locked_labels_read": False,
    }
    report["claim_boundary"] = (
        "Finite synthetic Boolean ANF active identification on a 10-bit state space. "
        "The development split is an adaptive query oracle; the locked split is not read. "
        "Unique identification is conditional on the declared degree-bounded grammar "
        "and development agreement, not proof of open-world rule recovery."
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--families", type=int, default=64)
    parser.add_argument("--input-dim", type=int, default=10)
    parser.add_argument("--output-dim", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20261114)
    parser.add_argument("--degrees", type=int, nargs="+", default=[3, 4, 5])
    parser.add_argument("--json", type=Path, required=True)
    args = parser.parse_args()
    report = run_frontier(
        families=args.families, input_dim=args.input_dim,
        output_dim=args.output_dim, seed=args.seed,
        degrees=tuple(args.degrees),
    )
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report["degree_summaries"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
