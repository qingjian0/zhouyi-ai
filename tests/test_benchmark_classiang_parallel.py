import importlib.util
from pathlib import Path
import unittest


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "benchmarks"
    / "benchmark_classiang_parallel.py"
)
SPEC = importlib.util.spec_from_file_location(
    "benchmark_classiang_parallel", MODULE_PATH,
)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("cannot load paired Classiang benchmark module")
BENCHMARK = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BENCHMARK)


class ParallelBenchmarkTests(unittest.TestCase):
    def test_quick_benchmark_reports_paired_latency_and_scope(self):
        report = BENCHMARK.run_benchmark(
            dimensions=(8,), orders=(2,), warmup=0, repeats=5,
        )
        self.assertEqual(report["schema_version"], 1)
        self.assertFalse(report["semantic_accuracy_claim"])
        self.assertFalse(report["training_throughput_claim"])
        self.assertFalse(report["gpu_or_multicore_claim"])
        self.assertEqual(len(report["results"]), 1)
        result = report["results"][0]
        self.assertEqual(result["relation_count"], 2)
        self.assertGreater(result["python"]["median_ms"], 0)
        self.assertGreaterEqual(
            result["python"]["p95_ms"], result["python"]["median_ms"],
        )
        if report["environment"]["numpy_available"]:
            self.assertIsNotNone(result["numpy"])
            self.assertGreater(result["numpy"]["median_ms"], 0)
            self.assertIsNotNone(result["numpy_over_python_speedup"])
        else:
            self.assertIsNone(result["numpy"])
            self.assertIsNone(result["numpy_over_python_speedup"])


if __name__ == "__main__":
    unittest.main()
