"""Run unittest discovery in deterministic, module-preserving parallel shards.

The normal suite is partitioned by top-level discovered module suites. Tests
within a module remain together; weighted greedy assignment balances test
counts without dropping or duplicating cases.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import unittest


def _iter_cases(suite):
    if isinstance(suite, unittest.TestSuite):
        for item in suite:
            yield from _iter_cases(item)
    else:
        yield suite


SLOW_RESEARCH_TEST_IDS = frozenset({
    "test_cpg_ei_structure_discovery.TestCpgEiStructureDiscovery.test_multiseed_structure_discovery_diagnostic",
    "test_cpg_ei_structure_discovery.TestCpgEiStructureDiscovery.test_normalized_candidate_score_ablation",
    "test_cpg_ei_structure_discovery.TestCpgEiStructureDiscovery.test_second_teacher_family_gf2_parity_structure_diagnostic",
    "test_cpg_ei_selection_sweep.CpgEiSelectionSweepTests.test_small_multifamily_sweep_reports_separate_metrics",
})


def filter_test_suite(suite, excluded_test_ids):
    """Return a fresh suite with only explicitly deferred test IDs removed."""
    if isinstance(suite, unittest.TestSuite):
        kept = []
        excluded_count = 0
        for item in suite:
            filtered, removed = filter_test_suite(item, excluded_test_ids)
            excluded_count += removed
            if filtered is not None:
                kept.append(filtered)
        return unittest.TestSuite(kept), excluded_count
    if suite.id() in excluded_test_ids:
        return None, 1
    return suite, 0


def partition_test_suites(suites, shard_count: int):
    """Return deterministic shard suites and per-shard test counts."""
    if isinstance(shard_count, bool) or not isinstance(shard_count, int) or shard_count < 1:
        raise ValueError("shard_count must be a positive integer")

    entries = []
    for index, suite in enumerate(suites):
        cases = list(_iter_cases(suite))
        key = cases[0].id() if cases else f"empty-suite-{index:08d}"
        entries.append((len(cases), key, index, suite))

    buckets = [[] for _ in range(shard_count)]
    counts = [0] * shard_count
    for count, key, index, suite in sorted(
        entries, key=lambda item: (-item[0], item[1], item[2]),
    ):
        target = min(range(shard_count), key=lambda shard: (counts[shard], shard))
        buckets[target].append((key, index, suite))
        counts[target] += count

    shard_suites = [
        unittest.TestSuite(item[2] for item in sorted(bucket, key=lambda item: (item[0], item[1])))
        for bucket in buckets
    ]
    return shard_suites, counts


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard-index", type=int, required=True)
    parser.add_argument("--shard-count", type=int, default=4)
    args = parser.parse_args(argv)
    if args.shard_count < 1 or not 0 <= args.shard_index < args.shard_count:
        parser.error("shard-index must be within [0, shard-count) and shard-count must be positive")

    root = Path(__file__).resolve().parents[1]
    discovered = unittest.defaultTestLoader.discover(
        start_dir=str(root / "tests"), pattern="test*.py",
    )
    module_suites = list(discovered)
    if not module_suites:
        parser.error("no unittest modules were discovered")
    filtered_modules = []
    excluded_count = 0
    for module_suite in module_suites:
        filtered, removed = filter_test_suite(module_suite, SLOW_RESEARCH_TEST_IDS)
        excluded_count += removed
        if any(_iter_cases(filtered)):
            filtered_modules.append(filtered)

    shards, counts = partition_test_suites(filtered_modules, args.shard_count)
    selected = shards[args.shard_index]
    module_count = sum(1 for _ in selected)
    total = sum(counts)
    print(
        f"UNITTEST_SHARD index={args.shard_index} count={args.shard_count} "
        f"modules={module_count} tests={counts[args.shard_index]} total={total} excluded={excluded_count}",
        flush=True,
    )
    result = unittest.TextTestRunner(verbosity=1).run(selected)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
