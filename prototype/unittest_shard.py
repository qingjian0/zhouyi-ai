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

    shards, counts = partition_test_suites(module_suites, args.shard_count)
    selected = shards[args.shard_index]
    module_count = sum(1 for _ in selected)
    total = sum(counts)
    print(
        f"UNITTEST_SHARD index={args.shard_index} count={args.shard_count} "
        f"modules={module_count} tests={counts[args.shard_index]} total={total}",
        flush=True,
    )
    result = unittest.TextTestRunner(verbosity=1).run(selected)
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
