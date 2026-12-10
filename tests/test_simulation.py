import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from simulation import QuerySample, simulate_query, generate_workload, run_baselines


class ConsistencySimulationTests(unittest.TestCase):
    def setUp(self):
        self.sample = QuerySample(
            query_id=1,
            semantic_class="C2",
            query_intent="latest",
            base_latency_ms=10.0,
            global_visibility_lag_ms=60.0,
            session_visibility_lag_ms=20.0,
        )

    def test_strong_waits_for_latest_global_state(self):
        result = simulate_query(self.sample, "Strong", 40.0)
        self.assertEqual(result.wait_time_ms, 60.0)
        self.assertEqual(result.residual_staleness_ms, 0.0)

    def test_bounded_limits_residual_staleness_to_budget(self):
        result = simulate_query(self.sample, "Bounded", 40.0)
        self.assertEqual(result.wait_time_ms, 20.0)
        self.assertEqual(result.residual_staleness_ms, 40.0)

    def test_session_waits_for_own_session_write(self):
        result = simulate_query(self.sample, "Session", 40.0)
        self.assertEqual(result.wait_time_ms, 20.0)
        self.assertEqual(result.residual_staleness_ms, 40.0)

    def test_eventually_does_not_wait(self):
        result = simulate_query(self.sample, "Eventually", 40.0)
        self.assertEqual(result.wait_time_ms, 0.0)
        self.assertEqual(result.residual_staleness_ms, 60.0)

    def test_unknown_level_is_rejected(self):
        with self.assertRaises(ValueError):
            simulate_query(self.sample, "Unknown", 40.0)

    def test_generation_is_reproducible(self):
        first = generate_workload(20, 0.5, 123)
        second = generate_workload(20, 0.5, 123)
        self.assertEqual(first, second)

    def test_all_baselines_produce_results(self):
        samples = generate_workload(50, 0.5, 42)
        all_results, summaries = run_baselines(samples, 40.0)
        self.assertEqual(len(all_results), 50 * 4)
        self.assertEqual(len(summaries), 4)
        self.assertEqual({row["consistency"] for row in summaries},
                         {"Strong", "Bounded", "Session", "Eventually"})


if __name__ == "__main__":
    unittest.main(verbosity=2)
