"""Paired CPU inference benchmark for the native sparse hyperedge model.

Run from the repository root:
    python -m benchmarks.benchmark_classiang_parallel --repeats 100 --warmup 10

This measures end-to-end query scoring for the scalar Python and optional
NumPy backends on the same deterministic synthetic graph and queries. It is a
microbenchmark, not a semantic-accuracy, training-throughput, GPU, or
multi-core benchmark.
"""
from __future__ import annotations

import argparse
import json
import math
import platform
import statistics
import sys
import time

from prototype.classiang_native import EvidenceRef, Relation, Symbol, SymbolGraph
from prototype.classiang_native_operator_model import NativeCompositionQuery
from prototype.classiang_native_parallel import ParallelSparseHyperedgeModel


def _synthetic_graph(relation_count: int = 8) -> SymbolGraph:
    evidence = tuple(
        EvidenceRef(
            f"e{i}", f"source-{i}", f"family-{i}", f"synthetic:{i}",
            "CC0", True,
        )
        for i in range(relation_count)
    )
    symbols = []
    relations = []
    for i in range(relation_count):
        left_id, right_id = f"s{i}-a", f"s{i}-b"
        evidence_id = f"e{i}"
        symbols.extend((
            Symbol(left_id, "synthetic", "agent", (("index", str(i)),), (evidence_id,)),
            Symbol(right_id, "synthetic", "state", (("index", str(i)),), (evidence_id,)),
        ))
        relations.append(Relation(
            f"r{i}", f"relation-{i % 4}",
            (("agent", left_id), ("result", right_id)),
            (evidence_id,),
        ))
    graph = SymbolGraph(evidence, tuple(symbols), tuple(relations))
    graph.validate()
    return graph


def _measure(model, graph, query, backend: str, warmup: int, repeats: int) -> dict:
    for _ in range(warmup):
        model.predict_query(graph, query, backend=backend)
    samples_ms = []
    for _ in range(repeats):
        started = time.perf_counter_ns()
        model.predict_query(graph, query, backend=backend)
        samples_ms.append((time.perf_counter_ns() - started) / 1_000_000)
    ordered = sorted(samples_ms)
    p95_index = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    median_ms = statistics.median(ordered)
    return {
        "median_ms": median_ms,
        "p95_ms": ordered[p95_index],
        "queries_per_second_at_median": 1000.0 / median_ms if median_ms else None,
        "samples": repeats,
    }


def run_benchmark(
    *, dimensions: tuple[int, ...] = (16, 32), orders: tuple[int, ...] = (2, 4, 8),
    warmup: int = 10, repeats: int = 100,
) -> dict:
    if warmup < 0 or repeats < 5:
        raise ValueError("warmup must be non-negative and repeats must be at least 5")
    if not dimensions or any(not 4 <= value <= 128 for value in dimensions):
        raise ValueError("dimensions must be non-empty values between 4 and 128")
    if not orders or any(not 2 <= value <= 8 for value in orders):
        raise ValueError("orders must be non-empty values between 2 and 8")

    graph = _synthetic_graph(max(orders))
    results = []
    numpy_available = True
    try:
        import numpy  # noqa: F401
    except ImportError:
        numpy_available = False

    for dimension in dimensions:
        model = ParallelSparseHyperedgeModel.initialize(
            graph, dimension=dimension, max_order=max(orders), seed=20261129,
        )
        for order in orders:
            query = NativeCompositionQuery(
                tuple(f"r{i}" for i in range(order)), (),
            )
            python_result = _measure(
                model, graph, query, "python", warmup, repeats,
            )
            row = {
                "dimension": dimension,
                "relation_count": order,
                "python": python_result,
                "numpy": None,
                "numpy_over_python_speedup": None,
            }
            if numpy_available:
                numpy_result = _measure(
                    model, graph, query, "numpy", warmup, repeats,
                )
                row["numpy"] = numpy_result
                row["numpy_over_python_speedup"] = (
                    python_result["median_ms"] / numpy_result["median_ms"]
                    if numpy_result["median_ms"] else None
                )
            results.append(row)

    return {
        "schema_version": 1,
        "benchmark": "classiang_parallel_sparse_hyperedge_cpu_query",
        "scope": "end_to_end_query_scoring_on_deterministic_synthetic_graph",
        "semantic_accuracy_claim": False,
        "training_throughput_claim": False,
        "gpu_or_multicore_claim": False,
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor() or "unspecified",
            "numpy_available": numpy_available,
        },
        "configuration": {
            "dimensions": list(dimensions),
            "orders": list(orders),
            "warmup": warmup,
            "repeats": repeats,
            "seed": 20261129,
        },
        "results": results,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", default="16,32")
    parser.add_argument("--orders", default="2,4,8")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    try:
        report = run_benchmark(
            dimensions=tuple(int(item) for item in args.dimensions.split(",")),
            orders=tuple(int(item) for item in args.orders.split(",")),
            warmup=args.warmup,
            repeats=args.repeats,
        )
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    encoded = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True)
    if args.output:
        from pathlib import Path
        Path(args.output).write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
