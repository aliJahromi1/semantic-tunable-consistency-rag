import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hybrid_simulation import generate_semantic_workload, run_hybrid_experiment
from run_sensitivity import (
    WEIGHT_PROFILES,
    parse_seeds,
    run_alpha_sweep,
    run_update_intensity_sweep,
    run_weight_sensitivity,
)


class AblationAndSensitivityTests(unittest.TestCase):
    def setUp(self):
        self.budgets = {"C0": 250.0, "C1": 100.0, "C2": 40.0, "C3": 0.0}
        self.weights = (0.25, 0.30, 0.45)

    def test_strong_validator_and_unconstrained_validator_ablation_roles(self):
        events = generate_semantic_workload(
            number_of_queries=300,
            update_intensity=0.8,
            seed=42,
        )
        _, summaries, _ = run_hybrid_experiment(
            events=events,
            policies=(
                "Strong",
                "Strong+Validator",
                "UnconstrainedLinUCB+Validator",
                "RuleOnly",
                "HybridRuleLinUCB",
            ),
        )
        by_policy = {row["policy"]: row for row in summaries}

        # Strong+Validator eliminates ACL breaches and aborts, matching zero-leakage safety
        self.assertEqual(by_policy["Strong+Validator"]["security_breaches"], 0)
        self.assertEqual(by_policy["Strong+Validator"]["integrity_breaches"], 0)
        self.assertEqual(by_policy["Strong+Validator"]["aborts"], 0)

        # HybridRuleLinUCB matches zero breaches/aborts at strictly lower latency than Strong+Validator
        self.assertEqual(by_policy["HybridRuleLinUCB"]["security_breaches"], 0)
        self.assertEqual(by_policy["HybridRuleLinUCB"]["integrity_breaches"], 0)
        self.assertEqual(by_policy["HybridRuleLinUCB"]["aborts"], 0)
        self.assertLess(
            by_policy["HybridRuleLinUCB"]["avg_latency_ms"],
            by_policy["Strong+Validator"]["avg_latency_ms"],
        )

        # UnconstrainedLinUCB+Validator prevents leaks via Validator, but suffers aborts without SafetyRuleEngine
        self.assertEqual(by_policy["UnconstrainedLinUCB+Validator"]["security_breaches"], 0)
        self.assertEqual(by_policy["UnconstrainedLinUCB+Validator"]["integrity_breaches"], 0)
        self.assertGreater(by_policy["UnconstrainedLinUCB+Validator"]["aborts"], 0)

    def test_sensitivity_sweeps_produce_valid_aggregated_rows(self):
        seeds = parse_seeds("42,43")
        self.assertEqual(seeds, (42, 43))

        intensity_rows = run_update_intensity_sweep(
            queries=60,
            seeds=seeds,
            intensities=(0.2, 0.8),
            bounded_staleness_ms=40.0,
            freshness_budgets_ms=self.budgets,
            latency_slo_ms=50.0,
            reward_weights=self.weights,
            alpha=0.5,
            policies=("Strong+Validator", "RuleOnly", "HybridRuleLinUCB"),
        )
        self.assertEqual(len(intensity_rows), 2 * 3)
        for row in intensity_rows:
            self.assertEqual(row["num_seeds"], 2)
            self.assertEqual(row["total_security_breaches"], 0)
            self.assertEqual(row["total_aborts"], 0)
            self.assertGreaterEqual(row["avg_reward_std"], 0.0)

        alpha_rows = run_alpha_sweep(
            queries=60,
            seeds=seeds,
            intensities=(0.5,),
            alphas=(0.0, 0.5),
            bounded_staleness_ms=40.0,
            freshness_budgets_ms=self.budgets,
            latency_slo_ms=50.0,
            reward_weights=self.weights,
        )
        self.assertEqual(len(alpha_rows), 2)
        self.assertTrue(all(r["total_aborts"] == 0 for r in alpha_rows))

        weight_rows = run_weight_sensitivity(
            queries=60,
            seeds=seeds,
            intensities=(0.5,),
            weight_profiles={
                "default_25_30_45": WEIGHT_PROFILES["default_25_30_45"],
                "balanced_33_33_34": WEIGHT_PROFILES["balanced_33_33_34"],
            },
            bounded_staleness_ms=40.0,
            freshness_budgets_ms=self.budgets,
            latency_slo_ms=50.0,
            alpha=0.5,
        )
        self.assertEqual(len(weight_rows), 2 * 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)