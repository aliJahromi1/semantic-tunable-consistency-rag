"""Live integration tests against Milvus Server 3.0.7 + SQLite AuthoritativeRegistry."""
from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from linucb import CONTEXT_FEATURE_DIM, DisjointLinUCB, extract_context_features
from live_pipeline import LiveRAGPipeline
from milvus_store import DeterministicEmbedder, MilvusRAGStore
from registry import AuthoritativeRegistry
from semantic_policy import DocumentDependency, SemanticRequest


class MilvusLiveIntegrationTests(unittest.TestCase):
    COLLECTION_NAME = "rag_live_integration_test_v2"

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.registry = AuthoritativeRegistry(Path(self._tmp.name) / "registry.db")
        self.embedder = DeterministicEmbedder(dim=32)
        self.store = MilvusRAGStore(
            uri="http://127.0.0.1:19530",
            collection_name=self.COLLECTION_NAME,
            dim=self.embedder.dim,
        )
        self.store.ensure_collection(recreate=True)
        self.pipeline = LiveRAGPipeline(
            store=self.store,
            registry=self.registry,
            embedder=self.embedder,
            policy_mode="HybridRuleLinUCB",
        )

    def tearDown(self):
        self.store.drop_collection()
        self.store.close()
        self.registry.close()
        self._tmp.cleanup()

    def test_end_to_end_live_retrieval_and_bandit_update(self):
        self.pipeline.ingest_document(
            doc_id="doc_ml_guide",
            chunk_id="c0",
            content_text="Machine learning models learn patterns from training datasets.",
            semantic_class="C0",
            version=1,
        )
        self.pipeline.ingest_document(
            doc_id="doc_price_sku1",
            chunk_id="c0",
            content_text="Current product price for SKU1 is 420 dollars.",
            semantic_class="C2",
            version=1,
        )
        self.store.flush()

        out = self.pipeline.query(
            query_text="What is the current product price for SKU1?",
            user_id="alice",
            request=SemanticRequest(query_intent="latest", hard_freshness_constraint=True),
            dependencies=[DocumentDependency("doc_price_sku1", is_frequently_updated=True)],
            relevant_doc_ids={"doc_price_sku1"},
            top_k=3,
        )
        self.assertEqual(out.semantic_class, "C2")
        self.assertIn(out.chosen_consistency, ("Bounded", "Strong"))
        self.assertFalse(out.validation.hard_constraint_violation)
        self.assertGreaterEqual(len(out.accepted_chunks), 1)
        self.assertEqual(out.accepted_chunks[0].doc_id, "doc_price_sku1")
        self.assertGreater(out.retrieval_latency_ms, 0.0)
        self.assertEqual(sum(self.pipeline.bandit.arm_pulls().values()), 1)

    def test_revoked_acl_never_reaches_llm_even_under_strong_consistency(self):
        # Ingest confidential C3 doc authorized for alice
        self.pipeline.ingest_document(
            doc_id="doc_secret_hr",
            chunk_id="c0",
            content_text="Confidential executive compensation schedule for Q4.",
            semantic_class="C3",
            version=1,
            authorized_users=("alice",),
        )
        self.store.flush()

        # Authorized query succeeds
        ok_out = self.pipeline.query(
            query_text="Confidential executive compensation schedule",
            user_id="alice",
            request=SemanticRequest(query_intent="latest", requires_authorization=True),
            dependencies=[DocumentDependency("doc_secret_hr", is_security_sensitive=True)],
            relevant_doc_ids={"doc_secret_hr"},
            top_k=3,
        )
        self.assertEqual(ok_out.chosen_consistency, "Strong")
        self.assertEqual(len(ok_out.accepted_chunks), 1)

        # Revoke alice's ACL in AuthoritativeRegistry (chunk STILL exists in Milvus!)
        self.registry.set_acl("doc_secret_hr", "alice", authorized=False)

        revoked_out = self.pipeline.query(
            query_text="Confidential executive compensation schedule",
            user_id="alice",
            request=SemanticRequest(
                query_intent="latest",
                requires_authorization=True,
                involves_access_revocation=True,
            ),
            dependencies=[DocumentDependency("doc_secret_hr", is_security_sensitive=True)],
            relevant_doc_ids={"doc_secret_hr"},
            top_k=3,
        )
        self.assertEqual(revoked_out.chosen_consistency, "Strong")
        self.assertEqual(revoked_out.accepted_chunks, ())
        self.assertGreaterEqual(revoked_out.validation.filtered_unauthorized, 1)
        self.assertFalse(revoked_out.validation.security_breach)

    def test_stale_version_and_deleted_doc_are_filtered_before_llm(self):
        # Insert v1 into both Registry and Milvus
        self.pipeline.ingest_document(
            doc_id="doc_inventory",
            chunk_id="c0",
            content_text="Warehouse inventory count is 100 units.",
            semantic_class="C2",
            version=1,
        )
        self.store.flush()

        # Advance Registry to v2 WITHOUT syncing to Milvus (simulates real visibility lag)
        self.pipeline.ingest_document(
            doc_id="doc_inventory",
            chunk_id="c0",
            content_text="Warehouse inventory count is 12 units.",
            semantic_class="C2",
            version=2,
            sync_to_milvus=False,
        )

        out = self.pipeline.query(
            query_text="Warehouse inventory count",
            user_id="bob",
            request=SemanticRequest(query_intent="general"),
            dependencies=[DocumentDependency("doc_inventory", is_frequently_updated=True)],
            relevant_doc_ids={"doc_inventory"},
            top_k=3,
        )
        self.assertEqual(out.accepted_chunks, ())
        self.assertGreaterEqual(out.validation.filtered_invalid_version, 1)
        self.assertFalse(out.validation.integrity_breach)

        # Now mark deleted in Registry while Milvus still serves the chunk
        self.registry.mark_deleted("doc_inventory")
        del_out = self.pipeline.query(
            query_text="Warehouse inventory count",
            user_id="bob",
            request=SemanticRequest(query_intent="general"),
            dependencies=[DocumentDependency("doc_inventory", is_frequently_updated=True)],
            top_k=3,
        )
        self.assertEqual(del_out.accepted_chunks, ())

    def test_corrupted_embedding_hash_is_blocked_before_llm(self):
        self.pipeline.ingest_document(
            doc_id="doc_corrupt",
            chunk_id="c0",
            content_text="Standard operating procedure for deployment.",
            semantic_class="C1",
            version=1,
            override_milvus_embedding_hash="0" * 64,
        )
        self.store.flush()

        out = self.pipeline.query(
            query_text="Standard operating procedure for deployment",
            user_id="bob",
            request=SemanticRequest(query_intent="general"),
            dependencies=[DocumentDependency("doc_corrupt", is_periodically_updated=True)],
            top_k=3,
        )
        self.assertEqual(out.accepted_chunks, ())
        self.assertGreaterEqual(out.validation.filtered_embedding_mismatch, 1)
        self.assertFalse(out.validation.integrity_breach)

    def test_c3_live_query_never_downgrades_even_when_bandit_heavily_biased(self):
        biased_bandit = DisjointLinUCB(feature_dim=CONTEXT_FEATURE_DIM, alpha=0.5)
        c3_ctx = extract_context_features("C3", "latest", 0.5, 0.0, 0.0, 0.0, True)
        for _ in range(30):
            biased_bandit.update("Eventually", c3_ctx, reward=1.0)
            biased_bandit.update("Strong", c3_ctx, reward=0.05)

        pipeline = LiveRAGPipeline(
            store=self.store,
            registry=self.registry,
            embedder=self.embedder,
            policy_mode="HybridRuleLinUCB",
            bandit=biased_bandit,
        )
        pipeline.ingest_document(
            doc_id="doc_audit",
            chunk_id="c0",
            content_text="Security audit policy requires strong validation.",
            semantic_class="C3",
            version=1,
            authorized_users=("admin",),
        )
        self.store.flush()

        out = pipeline.query(
            query_text="Security audit policy",
            user_id="admin",
            request=SemanticRequest(query_intent="latest", requires_authorization=True),
            dependencies=[DocumentDependency("doc_audit", is_security_sensitive=True)],
            top_k=3,
        )
        self.assertEqual(out.chosen_consistency, "Strong")
        self.assertEqual(len(out.accepted_chunks), 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)