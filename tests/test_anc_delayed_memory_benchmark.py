import unittest
from prototype.anc_delayed_memory_benchmark import StreamConfig, benchmark, benchmark_sweep, generate_stream, run_policy, train_role_policy

class ANCDelayedMemoryBenchmarkTests(unittest.TestCase):
    def test_stream_is_seed_reproducible(self):
        cfg = StreamConfig(steps=100)
        self.assertEqual(generate_stream(cfg, 777), generate_stream(cfg, 777))
        self.assertNotEqual(generate_stream(cfg, 777), generate_stream(cfg, 778))

    def test_capacity_and_policy_contracts(self):
        cfg = StreamConfig(steps=100, memory_slots=3)
        stream = generate_stream(cfg, 11)
        result = run_policy(stream, cfg, "always")
        self.assertEqual(result["write_rate"], 1.0)
        self.assertGreaterEqual(result["memory_occupancy"], 0.0)
        self.assertLessEqual(result["memory_occupancy"], 1.0)
        with self.assertRaisesRegex(ValueError, "unknown policy"):
            run_policy(stream, cfg, "oracle")

    def test_role_policy_is_finite_and_dimensioned(self):
        cfg = StreamConfig(steps=80)
        global_p = train_role_policy(cfg, seed=777, episodes=3, role_conditioned=False)
        role_p = train_role_policy(cfg, seed=777, episodes=3, role_conditioned=True)
        self.assertEqual(len(global_p), 1)
        self.assertEqual(len(role_p), len(cfg.role_probabilities))
        self.assertTrue(all(0.0 < p < 1.0 for p in role_p))

    def test_multiseed_reports_dispersion_and_paired_delta(self):
        result = benchmark_sweep(start_seed=777, seeds=3, episodes=4)
        self.assertEqual(result["seeds"], 3)
        self.assertEqual(len(result["role_conditioned_minus_global_utility"]["paired_deltas"]), 3)
        self.assertIn("sample_std", result["aggregate"]["learned_role"]["utility_per_step"])

    def test_benchmark_reports_controls_and_scope(self):
        result = benchmark(seed=777, episodes=8)
        self.assertTrue(result["train_test_seeds_disjoint"])
        self.assertEqual(set(result["results"]), {"always", "never", "random", "learned_global", "learned_role"})
        self.assertIn("not LM training", result["scope_note"])

if __name__ == "__main__": unittest.main()
