import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from linucb import (
    CONTEXT_FEATURE_DIM,
    DisjointLinUCB,
    HybridConsistencyController,
    extract_context_features,
)
from semantic_policy import DocumentDependency, SemanticRequest


class LinUCBControllerTests(unittest.TestCase):
    def test_sherman_morrison_matches_exact_inverse(self):
        reg = 1.5
        dim = 3
        bandit = DisjointLinUCB(
            actions=("Bounded", "Strong"),
            feature_dim=dim,
            alpha=0.5,
            regularization=reg,
        )
        contexts = [
            [1.0, 0.5, -0.2],
            [1.0, -0.3, 0.8],
            [1.0, 0.9, 0.4],
            [0.5, 0.2, 1.1],
        ]
        exact_a = [[reg if i == j else 0.0 for j in range(dim)] for i in range(dim)]
        for idx, x in enumerate(contexts):
            bandit.update("Bounded", x, reward=0.5 + 0.1 * idx)
            for i in range(dim):
                for j in range(dim):
                    exact_a[i][j] += x[i] * x[j]

        a_inv = bandit.get_arm_inverse("Bounded")
        for i in range(dim):
            for j in range(dim):
                product_ij = sum(exact_a[i][k] * a_inv[k][j] for k in range(dim))
                expected = 1.0 if i == j else 0.0
                self.assertAlmostEqual(product_ij, expected, places=9)

    def test_forbidden_high_reward_action_is_never_selected_for_c3_or_c2(self):
        bandit = DisjointLinUCB(feature_dim=CONTEXT_FEATURE_DIM, alpha=0.5)
        controller = HybridConsistencyController(bandit=bandit)

        c3_context = extract_context_features(
            semantic_class="C3",
            query_intent="latest",
            update_intensity=0.8,
            observed_global_lag_ms=60.0,
            observed_session_lag_ms=20.0,
            freshness_budget_ms=0.0,
            hard_freshness_constraint=True,
        )
        c2_context = extract_context_features(
            semantic_class="C2",
            query_intent="latest",
            update_intensity=0.8,
            observed_global_lag_ms=60.0,
            observed_session_lag_ms=20.0,
            freshness_budget_ms=40.0,
            hard_freshness_constraint=True,
        )

        for _ in range(40):
            bandit.update("Eventually", c3_context, reward=1.0)
            bandit.update("Session", c3_context, reward=0.95)
            bandit.update("Strong", c3_context, reward=0.10)

            bandit.update("Eventually", c2_context, reward=1.0)
            bandit.update("Session", c2_context, reward=0.95)
            bandit.update("Bounded", c2_context, reward=0.20)
            bandit.update("Strong", c2_context, reward=0.10)

        self.assertEqual(bandit.select_action(c3_context), "Eventually")
        self.assertEqual(bandit.select_action(c2_context), "Eventually")

        c3_req = SemanticRequest(query_intent="latest", requires_authorization=True)
        c3_docs = [DocumentDependency("sec_doc", is_security_sensitive=True)]
        c3_decision, c3_chosen = controller.select_policy(c3_req, c3_docs, c3_context)
        self.assertEqual(c3_decision.semantic_class, "C3")
        self.assertEqual(c3_chosen, "Strong")

        c2_req = SemanticRequest(query_intent="latest", hard_freshness_constraint=True)
        c2_docs = [DocumentDependency("price_doc", is_frequently_updated=True)]
        c2_decision, c2_chosen = controller.select_policy(c2_req, c2_docs, c2_context)
        self.assertEqual(c2_decision.semantic_class, "C2")
        self.assertIn(c2_chosen, ("Bounded", "Strong"))
        self.assertNotIn(c2_chosen, ("Eventually", "Session"))

    def test_linucb_learns_context_dependent_optimal_safe_arm(self):
        bandit = DisjointLinUCB(
            actions=("Eventually", "Session", "Bounded", "Strong"),
            feature_dim=3,
            alpha=0.4,
        )
        ctx_a = (1.0, 1.0, 0.0)
        ctx_b = (1.0, 0.0, 1.0)
        allowed = ("Bounded", "Strong")

        for _ in range(50):
            arm_a = bandit.select_action(ctx_a, allowed_actions=allowed)
            reward_a = 0.92 if arm_a == "Bounded" else 0.35
            bandit.update(arm_a, ctx_a, reward_a)

            arm_b = bandit.select_action(ctx_b, allowed_actions=allowed)
            reward_b = 0.92 if arm_b == "Strong" else 0.35
            bandit.update(arm_b, ctx_b, reward_b)

        self.assertEqual(bandit.select_action(ctx_a, allowed_actions=allowed), "Bounded")
        self.assertEqual(bandit.select_action(ctx_b, allowed_actions=allowed), "Strong")

    def test_rejects_empty_allowed_actions_or_bad_context_dim(self):
        bandit = DisjointLinUCB(feature_dim=4)
        with self.assertRaises(ValueError):
            bandit.select_action([1.0, 0.0, 0.0, 0.0], allowed_actions=())
        with self.assertRaises(ValueError):
            bandit.select_action([1.0, 0.0], allowed_actions=("Strong",))
        with self.assertRaises(ValueError):
            bandit.update("Strong", [1.0, float("nan"), 0.0, 0.0], reward=0.5)

    def test_min_pulls_per_arm_explores_safe_arms_without_breaking_safety(self):
        bandit = DisjointLinUCB(
            feature_dim=CONTEXT_FEATURE_DIM,
            alpha=0.5,
            min_pulls_per_arm=1,
        )
        controller = HybridConsistencyController(bandit=bandit)

        base_ctx = extract_context_features("C3", "latest", 0.5, 10.0, 5.0, 0.0, True)
        for _ in range(15):
            bandit.update("Strong", base_ctx, reward=1.0)

        _, chosen_c3 = controller.select_policy(
            SemanticRequest(query_intent="latest", requires_authorization=True),
            [DocumentDependency("d_sec", is_security_sensitive=True)],
            base_ctx,
        )
        self.assertEqual(chosen_c3, "Strong")

        _, chosen_c2 = controller.select_policy(
            SemanticRequest(query_intent="latest", hard_freshness_constraint=True),
            [DocumentDependency("d_ops", is_frequently_updated=True)],
            extract_context_features("C2", "latest", 0.5, 10.0, 5.0, 40.0, True),
        )
        self.assertEqual(chosen_c2, "Bounded")
        bandit.update("Bounded", base_ctx, reward=0.8)

        _, chosen_c1 = controller.select_policy(
            SemanticRequest(query_intent="general"),
            [DocumentDependency("d_int", is_periodically_updated=True)],
            extract_context_features("C1", "general", 0.5, 10.0, 5.0, 100.0, False),
        )
        self.assertEqual(chosen_c1, "Session")
        bandit.update("Session", base_ctx, reward=0.7)

        _, chosen_c0 = controller.select_policy(
            SemanticRequest(query_intent="general"),
            [DocumentDependency("d_pub")],
            extract_context_features("C0", "general", 0.5, 10.0, 5.0, 250.0, False),
        )
        self.assertEqual(chosen_c0, "Eventually")


if __name__ == "__main__":
    unittest.main(verbosity=2)