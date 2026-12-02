import importlib
import unittest

from prototype.unittest_shard import SLOW_RESEARCH_TEST_IDS, filter_test_suite, partition_test_suites


class _ShardFixtureA(unittest.TestCase):
    def test_a(self):
        pass

    def test_b(self):
        pass


class _ShardFixtureB(unittest.TestCase):
    def test_c(self):
        pass


class _ShardFixtureC(unittest.TestCase):
    def test_d(self):
        pass


class UnittestShardPartitionTests(unittest.TestCase):
    def test_partition_preserves_every_test_exactly_once(self):
        suites = [
            unittest.TestSuite([_ShardFixtureA("test_a"), _ShardFixtureA("test_b")]),
            unittest.TestSuite([_ShardFixtureB("test_c")]),
            unittest.TestSuite([_ShardFixtureC("test_d")]),
        ]
        shards, counts = partition_test_suites(suites, 2)
        actual = [case.id() for shard in shards for case in _iter_cases(shard)]
        expected = [
            _ShardFixtureA("test_a").id(),
            _ShardFixtureA("test_b").id(),
            _ShardFixtureB("test_c").id(),
            _ShardFixtureC("test_d").id(),
        ]
        self.assertEqual(sorted(actual), sorted(expected))
        self.assertEqual(len(actual), len(set(actual)))
        self.assertEqual(sum(counts), len(expected))

    def test_filter_defers_only_the_explicit_slow_research_test_ids(self):
        suite = unittest.TestSuite([
            _ShardFixtureA("test_a"),
            _ShardFixtureA("test_b"),
        ])
        excluded_id = _ShardFixtureA("test_a").id()
        filtered, excluded_count = filter_test_suite(suite, {excluded_id})
        self.assertEqual(excluded_count, 1)
        self.assertEqual([case.id() for case in _iter_cases(filtered)], [_ShardFixtureA("test_b").id()])
        self.assertEqual(len(SLOW_RESEARCH_TEST_IDS), 4)

    def test_deferred_research_test_ids_resolve_to_real_cases(self):
        for test_id in SLOW_RESEARCH_TEST_IDS:
            module_name, class_name, method_name = test_id.split(".")
            module = importlib.import_module(f"tests.{module_name}")
            test_class = getattr(module, class_name)
            self.assertTrue(callable(getattr(test_class, method_name)))

    def test_partition_is_deterministic_and_keeps_module_suites_intact(self):
        suites = [
            unittest.TestSuite([_ShardFixtureA("test_a"), _ShardFixtureA("test_b")]),
            unittest.TestSuite([_ShardFixtureB("test_c")]),
            unittest.TestSuite([_ShardFixtureC("test_d")]),
        ]
        first, first_counts = partition_test_suites(suites, 2)
        second, second_counts = partition_test_suites(suites, 2)
        first_ids = [[case.id() for case in _iter_cases(shard)] for shard in first]
        second_ids = [[case.id() for case in _iter_cases(shard)] for shard in second]
        self.assertEqual(first_ids, second_ids)
        self.assertEqual(first_counts, second_counts)
        class_locations = {}
        for shard_index, shard in enumerate(first):
            for case in _iter_cases(shard):
                class_locations.setdefault(type(case), set()).add(shard_index)
        self.assertTrue(all(len(locations) == 1 for locations in class_locations.values()))


def _iter_cases(suite):
    if isinstance(suite, unittest.TestSuite):
        for item in suite:
            yield from _iter_cases(item)
    else:
        yield suite


if __name__ == "__main__":
    unittest.main()
