"""Reproducible synthetic budget benchmark for the ANC native cognition runtime."""
from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
from pathlib import Path

from prototype.anc_native_cognition import ANCCognitionConfig, run_anc_native_cognition
from prototype.classiang_engine import (
    ClassExample, FeatureAtom, FeatureCandidate, Observation, select_aspects,
)
from prototype.classiang_native import EvidenceRef
from prototype.classiang_pipeline import ClassiangCycleRequest


def _observation(name, atoms):
    evidence = (f"evidence:{name}",)
    features = tuple(
        FeatureCandidate(f"{name}:{index}", atom, evidence, (("recognition", 0.9),))
        for index, atom in enumerate(atoms)
    )
    return Observation(name, f"subject:{name}", "mechanics", evidence, features)


def _example(name, atoms):
    item = _observation(name, atoms)
    return ClassExample(item, "recognition", select_aspects(item, purpose="recognition").selected)


def _fixture():
    common = FeatureAtom("function", "transfers-load")
    metal = FeatureAtom("attribute", "metal")
    wood = FeatureAtom("attribute", "wood")
    query = _observation("query", (common, metal))
    request = ClassiangCycleRequest(
        class_id="load-transfer",
        purpose="recognition",
        validity_scope="synthetic-benchmark-only",
        query_observation=query,
        positive_examples=(
            _example("positive-a", (common, metal)),
            _example("positive-b", (common, wood)),
        ),
        negative_examples=(_example("negative", (metal,)),),
    )
    evidence = {}
    for name in ("query", "positive-a", "positive-b", "negative"):
        evidence_id = f"evidence:{name}"
        evidence[evidence_id] = EvidenceRef(
            evidence_id, f"source:{name}", f"family:{name}",
            "section:1", "CC-BY-4.0", True,
        )
    return request, evidence


def _percentile(values, fraction):
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return ordered[index]


def run_benchmark(iterations: int = 7) -> dict:
    if isinstance(iterations, bool) or not isinstance(iterations, int) or iterations < 3:
        raise ValueError("iterations must be an integer >= 3")
    request, evidence = _fixture()
    arms = []
    for workers, parallel_min_candidates in ((1, 16), (3, 1)):
        samples = []
        final = None
        config = ANCCognitionConfig(
            max_depth=2, max_candidates=64, max_states=2000,
            max_workers=workers, parallel_min_candidates=parallel_min_candidates,
            max_refinements=16,
        )
        for index in range(iterations + 1):
            started = time.perf_counter()
            final = run_anc_native_cognition(
                request, evidence,
                task_id=f"benchmark-{workers}-{index}",
                scope="synthetic-benchmark",
                config=config,
            )
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            if index > 0:  # discard the first warm-up run
                samples.append(elapsed_ms)
        assert final is not None
        arms.append({
            "max_workers": workers,
            "parallel_min_candidates": parallel_min_candidates,
            "parallel_agents_used": final.parallel_agents_used,
            "iterations": iterations,
            "latency_ms_median": statistics.median(samples),
            "latency_ms_p95": _percentile(samples, 0.95),
            "candidate_count": len(final.candidate_assessments),
            "search_states": final.search_states,
            "accepted": final.accepted_count,
            "abstained": final.abstained_count,
            "rejected": final.rejected_count,
            "refinements_used": final.refinements_used,
            "search_truncated": final.search_truncated,
        })
    return {
        "schema_version": "anc-native-cognition-benchmark-v1",
        "dataset": "deterministic synthetic Classiang fixture; not Gold",
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "arms": arms,
        "interpretation": (
            "This measures runtime overhead on a tiny synthetic fixture only. "
            "It is not a capability benchmark, hardware speedup claim, or AGI result."
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=7)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run_benchmark(args.iterations)
    encoded = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)


if __name__ == "__main__":
    main()
