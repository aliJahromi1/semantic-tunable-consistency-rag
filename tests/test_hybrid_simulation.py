import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hybrid_simulation import (
    POLICY_NAMES,
    generate_semantic_workload,
    load_config,
    materialize_candidates,
    run_hybrid_experiment,
)
from semantic_policy import ALLOWED_POLICIES_BY_CLASS


class HybridSimulationTests(unittest.TestCase):
    def test_config_json_has_expected_monotonic_budgets(self):
        cfg = load_config(ROOT / "config.json")
        budgets = cfg["freshness_budgets_ms"]
        self.assertGreater(budgets["C0"], budgets["C1"])
        self.assertGreater(budgets["C1"], budgets["C2"])
        self.assertGreater(budgets["C2"], budgets["C3"])
        self.assertEqual(budgets["C3"], 0.0)

    def test_rule_only_and_hybrid_guarantee_zero_security_and_integrity_breaches(self):
        events = generate_semantic_workload(
            number_of_queries=300,
            update_intensity=0.7,
            seed=42,
        )
        all_records, summaries, _ = run_hybrid_experiment(
            events=events,
            bounded_staleness_ms=40.0,
            alpha=0.5,
        )
        by_policy = {row["policy"]: row for row in summaries}
        self.assertEqual(set(by_policy.keys()), set(POLICY_NAMES))

        for safe_policy in ("RuleOnly", "HybridRuleLinUCB"):
            self.assertEqual(by_policy[safe_policy]["security_breaches"], 0)
            self.assertEqual(by_policy[safe_policy]["integrity_breaches"], 0)

        # Verify every single decision of HybridRuleLinUCB stayed inside allowed mask
        for rec in all_records:
            if rec.policy == "HybridRuleLinUCB":
                self.assertIn(
                    rec.chosen_consistency,
                    ALLOWED_POLICIES_BY_CLASS[rec.semantic_class],
                )
                if rec.semantic_class == "C3":
                    self.assertEqual(rec.chosen_consistency, "Strong")

    def test_unprotected_ablations_exhibit_breaches_under_updates(self):
        events = generate_semantic_workload(
            number_of_queries=400,
            update_intensity=0.8,
            seed=7,
        )
        _, summaries, _ = run_hybrid_experiment(
            events=events,
            policies=("Eventually", "LatencyOnlyLinUCB", "UnconstrainedLinUCB", "HybridRuleLinUCB"),
        )
        by_policy = {row["policy"]: row for row in summaries}

        # Unprotected latency-driven / eventual policies leak invalid or unauthorized chunks
        self.assertGreater(
            by_policy["Eventually"]["security_breaches"]
            + by_policy["Eventually"]["integrity_breaches"],
            0,
        )
        self.assertGreater(
            by_policy["LatencyOnlyLinUCB"]["security_breaches"]
            + by_policy["LatencyOnlyLinUCB"]["integrity_breaches"],
            0,
        )
        # Proposed hybrid controller has zero breaches on the exact same workload
        self.assertEqual(by_policy["HybridRuleLinUCB"]["security_breaches"], 0)
        self.assertEqual(by_policy["HybridRuleLinUCB"]["integrity_breaches"], 0)

    def test_crn_candidate_anomalies_are_monotonic_in_staleness(self):
        events = generate_semantic_workload(number_of_queries=50, update_intensity=0.7, seed=99)
        for ev in events:
            _, u0, v0, e0 = materialize_candidates(ev.candidates, residual_staleness_ms=0.0)
            _, u40, v40, e40 = materialize_candidates(ev.candidates, residual_staleness_ms=40.0)
            _, u120, v120, e120 = materialize_candidates(ev.candidates, residual_staleness_ms=120.0)
            self.assertLessEqual(u0, u40)
            self.assertLessEqual(u40, u120)
            self.assertLessEqual(v0, v40)
            self.assertLessEqual(v40, v120)
            self.assertLessEqual(e0, e40)
            self.assertLessEqual(e40, e120)

    def test_experiment_is_fully_reproducible(self):
        events_1 = generate_semantic_workload(number_of_queries=100, update_intensity=0.5, seed=123)
        events_2 = generate_semantic_workload(number_of_queries=100, update_intensity=0.5, seed=123)
        self.assertEqual(events_1, events_2)

        _, sum_1, cls_1 = run_hybrid_experiment(events_1)
        _, sum_2, cls_2 = run_hybrid_experiment(events_2)
        self.assertEqual(sum_1, sum_2)
        self.assertEqual(cls_1, cls_2)


if __name__ == "__main__":
    unittest.main(verbosity=2)