import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from semantic_policy import (
    DocumentDependency,
    PostRetrievalValidator,
    RetrievalCandidate,
    SafetyRuleEngine,
    SemanticRequest,
    classify_semantic_requirements,
    compute_reward,
)


class SemanticPolicyTests(unittest.TestCase):
    def setUp(self):
        self.engine = SafetyRuleEngine()
        self.validator = PostRetrievalValidator()

    def test_strictest_dependency_wins(self):
        docs = [
            DocumentDependency("d0"),
            DocumentDependency("d1", is_periodically_updated=True),
            DocumentDependency("d2", is_frequently_updated=True),
        ]
        req = SemanticRequest(query_intent="latest")
        self.assertEqual(classify_semantic_requirements(req, docs), "C2")

    def test_security_requirement_always_forces_c3_and_strong_only(self):
        docs = [DocumentDependency("d0")]  # Static doc, but ACL check required
        req = SemanticRequest(requires_authorization=True)
        decision = self.engine.evaluate(req, docs)
        self.assertEqual(decision.semantic_class, "C3")
        self.assertEqual(decision.default_policy, "Strong")
        self.assertEqual(decision.allowed_policies, ("Strong",))
        self.assertTrue(decision.acl_check_mandatory)

    def test_validator_filters_unauthorized_and_invalid_before_llm(self):
        candidates = [
            RetrievalCandidate("d1", "c1", relevance=1.0, authorized=True),
            RetrievalCandidate("d2", "c2", relevance=1.0, authorized=False),
            RetrievalCandidate("d3", "c3", relevance=1.0, is_deleted=True),
            RetrievalCandidate("d4", "c4", relevance=1.0, embedding_hash_matches=False),
        ]
        req = SemanticRequest(query_intent="general")
        outcome = self.validator.validate(candidates, 10.0, 100.0, req)

        self.assertFalse(outcome.hard_constraint_violation)
        self.assertEqual(len(outcome.accepted_candidates), 1)
        self.assertEqual(outcome.accepted_candidates[0].doc_id, "d1")
        self.assertEqual(outcome.filtered_unauthorized, 1)
        self.assertEqual(outcome.filtered_invalid_version, 1)
        self.assertEqual(outcome.filtered_embedding_mismatch, 1)

    def test_hard_freshness_violation_aborts_and_returns_minus_one(self):
        candidates = [RetrievalCandidate("d1", "c1", relevance=1.0)]
        req = SemanticRequest(query_intent="latest", hard_freshness_constraint=True)
        outcome = self.validator.validate(
            candidates,
            residual_staleness_ms=15.0,
            freshness_budget_ms=0.0,
            request=req,
        )
        self.assertTrue(outcome.aborted)
        self.assertEqual(outcome.accepted_candidates, ())

        breakdown = compute_reward(
            total_latency_ms=10.0,
            residual_staleness_ms=15.0,
            freshness_budget_ms=0.0,
            validation=outcome,
            total_relevant_docs=1,
            query_intent="latest",
        )
        self.assertEqual(breakdown.reward, -1.0)
        self.assertEqual(breakdown.freshness_score, 0.0)

    def test_zero_freshness_budget_with_zero_staleness_gives_full_freshness(self):
        candidates = [RetrievalCandidate("d1", "c1", relevance=1.0)]
        req = SemanticRequest(query_intent="latest", hard_freshness_constraint=True)
        outcome = self.validator.validate(candidates, 0.0, 0.0, req)
        breakdown = compute_reward(
            total_latency_ms=50.0,
            residual_staleness_ms=0.0,
            freshness_budget_ms=0.0,
            validation=outcome,
            total_relevant_docs=1,
            latency_slo_ms=50.0,
        )
        expected = 0.25 * math.exp(-1.0) + 0.30 * 1.0 + 0.45 * 1.0
        self.assertAlmostEqual(breakdown.reward, expected, places=6)

    def test_historical_query_is_not_penalized_for_latest_staleness(self):
        candidates = [RetrievalCandidate("d1", "c1", relevance=1.0, version_matches=True)]
        req = SemanticRequest(
            query_intent="historical",
            hard_freshness_constraint=True,
            requested_version="v1",
        )
        outcome = self.validator.validate(candidates, 120.0, 40.0, req)
        self.assertFalse(outcome.hard_constraint_violation)
        breakdown = compute_reward(
            total_latency_ms=10.0,
            residual_staleness_ms=120.0,
            freshness_budget_ms=40.0,
            validation=outcome,
            total_relevant_docs=1,
            query_intent="historical",
        )
        self.assertEqual(breakdown.freshness_score, 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)