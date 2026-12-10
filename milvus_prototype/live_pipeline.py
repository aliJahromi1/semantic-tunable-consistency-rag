"""Live RAG retrieval pipeline connecting Phase 1 controllers (SafetyRuleEngine,
PostRetrievalValidator, DisjointLinUCB) to Milvus 3.0.7 and AuthoritativeRegistry.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from linucb import (
    CONTEXT_FEATURE_DIM,
    DisjointLinUCB,
    HybridConsistencyController,
    extract_context_features,
)
from semantic_policy import (
    DocumentDependency,
    PostRetrievalValidator,
    RetrievalCandidate,
    RewardBreakdown,
    SafetyRuleEngine,
    SemanticRequest,
    ValidationOutcome,
    compute_reward,
)

from milvus_store import (
    EmbeddingProvider,
    MilvusChunk,
    MilvusHit,
    MilvusRAGStore,
    VALID_CONSISTENCY_LEVELS,
    make_embedding_hash,
)
from registry import AuthoritativeRegistry


DEFAULT_LIVE_FRESHNESS_BUDGETS_MS: dict[str, float] = {
    "C0": 250.0,
    "C1": 100.0,
    "C2": 40.0,
    "C3": 0.0,
}


@dataclass(frozen=True)
class LiveQueryOutput:
    policy_mode: str
    semantic_class: str
    chosen_consistency: str
    embedding_latency_ms: float
    retrieval_latency_ms: float
    validation_latency_ms: float
    total_latency_ms: float
    measured_staleness_ms: float
    freshness_budget_ms: float
    raw_hits_count: int
    validation: ValidationOutcome
    reward_breakdown: RewardBreakdown
    accepted_chunks: tuple[MilvusHit, ...]


class LiveRAGPipeline:
    """Executes real Milvus searches under the hybrid semantic consistency controller."""

    def __init__(
        self,
        store: MilvusRAGStore,
        registry: AuthoritativeRegistry,
        embedder: EmbeddingProvider,
        policy_mode: str = "HybridRuleLinUCB",
        freshness_budgets_ms: dict[str, float] | None = None,
        latency_slo_ms: float = 50.0,
        reward_weights: tuple[float, float, float] = (0.25, 0.30, 0.45),
        alpha: float = 0.5,
        min_pulls_per_arm: int = 0,
        bandit: DisjointLinUCB | None = None,
    ) -> None:
        self.store = store
        self.registry = registry
        self.embedder = embedder
        self.policy_mode = policy_mode
        self.freshness_budgets_ms = dict(
            freshness_budgets_ms or DEFAULT_LIVE_FRESHNESS_BUDGETS_MS
        )
        self.latency_slo_ms = float(latency_slo_ms)
        self.reward_weights = reward_weights

        self.safety_engine = SafetyRuleEngine()
        self.validator = PostRetrievalValidator()
        self.bandit = bandit or DisjointLinUCB(
            feature_dim=CONTEXT_FEATURE_DIM,
            alpha=alpha,
            min_pulls_per_arm=min_pulls_per_arm,
        )
        self.hybrid_controller = HybridConsistencyController(
            safety_engine=self.safety_engine,
            bandit=self.bandit,
        )
        self._observed_staleness_ema_ms: float = 0.0
        self._observed_session_lag_ema_ms: float = 0.0

    def ingest_document(
        self,
        doc_id: str,
        chunk_id: str,
        content_text: str,
        semantic_class: str,
        version: int = 1,
        authorized_users: Sequence[str] = (),
        is_published: bool = True,
        is_deleted: bool = False,
        override_milvus_embedding_hash: str | None = None,
        sync_to_milvus: bool = True,
    ) -> MilvusChunk:
        """Write Document -> Chunk -> Embedding -> ACL to Registry and Milvus."""
        now_ms = int(time.time() * 1000)
        true_hash = make_embedding_hash(content_text, version, self.embedder.model_name)
        embedding = self.embedder.embed(content_text)

        self.registry.upsert_document(
            doc_id=doc_id,
            semantic_class=semantic_class,
            current_version=version,
            expected_embedding_hash=true_hash,
            is_published=is_published,
            is_deleted=is_deleted,
            updated_ts_ms=now_ms,
        )
        for uid in authorized_users:
            self.registry.set_acl(doc_id, uid, authorized=True, updated_ts_ms=now_ms)

        chunk = MilvusChunk(
            doc_id=doc_id,
            chunk_id=chunk_id,
            version=version,
            semantic_class=semantic_class,
            content_text=content_text,
            embedding_hash=override_milvus_embedding_hash or true_hash,
            embedding=embedding,
            is_published=is_published,
            is_deleted=is_deleted,
            published_ts_ms=now_ms,
        )
        if sync_to_milvus:
            self.store.upsert_chunks([chunk])
        return chunk

    def query(
        self,
        query_text: str,
        user_id: str,
        request: SemanticRequest,
        dependencies: Sequence[DocumentDependency],
        relevant_doc_ids: set[str] | None = None,
        top_k: int = 5,
        update_intensity_hint: float = 0.5,
        filter_expr: str | None = None,
    ) -> LiveQueryOutput:
        decision = self.safety_engine.evaluate(request, dependencies)
        semantic_class = decision.semantic_class
        budget_ms = self.freshness_budgets_ms[semantic_class]

        context = extract_context_features(
            semantic_class=semantic_class,
            query_intent=request.query_intent,
            update_intensity=update_intensity_hint,
            observed_global_lag_ms=self._observed_staleness_ema_ms,
            observed_session_lag_ms=self._observed_session_lag_ema_ms,
            freshness_budget_ms=budget_ms,
            hard_freshness_constraint=request.hard_freshness_constraint,
        )

        if self.policy_mode in VALID_CONSISTENCY_LEVELS:
            chosen = self.policy_mode
        elif self.policy_mode == "Strong+Validator":
            chosen = "Strong"
        elif self.policy_mode == "RuleOnly":
            chosen = decision.default_policy
        elif self.policy_mode == "HybridRuleLinUCB":
            _, chosen = self.hybrid_controller.select_policy(request, dependencies, context)
        elif self.policy_mode in ("UnconstrainedLinUCB", "UnconstrainedLinUCB+Validator"):
            chosen = self.bandit.select_action(context, allowed_actions=None)
        else:
            raise ValueError(f"Unknown policy_mode: {self.policy_mode}")

        enforce_filtering = self.policy_mode in (
            "Strong+Validator",
            "UnconstrainedLinUCB+Validator",
            "RuleOnly",
            "HybridRuleLinUCB",
        )

        t_emb0 = time.perf_counter()
        query_vec = self.embedder.embed(query_text)
        embedding_latency_ms = (time.perf_counter() - t_emb0) * 1000.0

        raw_hits, retrieval_latency_ms = self.store.search(
            query_vector=query_vec,
            top_k=top_k,
            consistency_level=chosen,
            filter_expr=filter_expr,
        )

        # Authoritative post-retrieval verification (ACL, version, deletion, embedding hash)
        t_val0 = time.perf_counter()
        query_now_ms = int(time.time() * 1000)
        candidates: list[RetrievalCandidate] = []
        hit_by_key: dict[tuple[str, str], MilvusHit] = {}
        max_staleness_ms = 0.0

        for hit in raw_hits:
            auth_doc = self.registry.get_document(hit.doc_id)
            authorized = self.registry.is_authorized(hit.doc_id, user_id)

            is_published = bool(
                hit.is_published and auth_doc is not None and auth_doc.is_published
            )
            is_deleted = bool(
                hit.is_deleted or auth_doc is None or auth_doc.is_deleted
            )

            if request.query_intent == "historical" and request.requested_version is not None:
                expected_ver = int(request.requested_version.lstrip("v"))
                version_matches = (auth_doc is not None) and (hit.version == expected_ver)
            else:
                version_matches = (auth_doc is not None) and (
                    hit.version == auth_doc.current_version
                )
                if auth_doc is not None and hit.version < auth_doc.current_version:
                    lag_ms = max(0.0, float(query_now_ms - auth_doc.updated_ts_ms))
                    if lag_ms > max_staleness_ms:
                        max_staleness_ms = lag_ms

            recomputed_hash = make_embedding_hash(
                hit.content_text, hit.version, self.embedder.model_name
            )
            embedding_hash_matches = (
                auth_doc is not None
                and hit.embedding_hash == recomputed_hash
                and (
                    request.query_intent == "historical"
                    or hit.embedding_hash == auth_doc.expected_embedding_hash
                )
            )

            if relevant_doc_ids is not None:
                relevance = 1.0 if hit.doc_id in relevant_doc_ids else 0.0
            else:
                relevance = max(0.0, min(1.0, (hit.score + 1.0) / 2.0))

            candidates.append(
                RetrievalCandidate(
                    doc_id=hit.doc_id,
                    chunk_id=hit.chunk_id,
                    relevance=relevance,
                    authorized=authorized,
                    is_published=is_published,
                    is_deleted=is_deleted,
                    version_matches=version_matches,
                    embedding_hash_matches=embedding_hash_matches,
                )
            )
            hit_by_key[(hit.doc_id, hit.chunk_id)] = hit

        validation = self.validator.validate(
            candidates=candidates,
            residual_staleness_ms=max_staleness_ms,
            freshness_budget_ms=budget_ms,
            request=request,
            enforce_filtering=enforce_filtering,
        )
        validation_latency_ms = (time.perf_counter() - t_val0) * 1000.0
        total_latency_ms = retrieval_latency_ms + validation_latency_ms

        total_relevant = (
            len(relevant_doc_ids)
            if relevant_doc_ids is not None
            else max(1, len(raw_hits))
        )
        reward_breakdown = compute_reward(
            total_latency_ms=total_latency_ms,
            residual_staleness_ms=max_staleness_ms,
            freshness_budget_ms=budget_ms,
            validation=validation,
            total_relevant_docs=total_relevant,
            query_intent=request.query_intent,
            latency_slo_ms=self.latency_slo_ms,
            k=top_k,
            weights=self.reward_weights,
        )

        # Online bandit update and telemetry EMA update
        if self.policy_mode == "HybridRuleLinUCB":
            self.hybrid_controller.update(chosen, context, reward_breakdown.reward)
        elif self.policy_mode in ("UnconstrainedLinUCB", "UnconstrainedLinUCB+Validator"):
            self.bandit.update(chosen, context, reward_breakdown.reward)

        self._observed_staleness_ema_ms = (
            0.7 * self._observed_staleness_ema_ms + 0.3 * max_staleness_ms
        )
        self._observed_session_lag_ema_ms = (
            0.7 * self._observed_session_lag_ema_ms + 0.3 * (0.5 * max_staleness_ms)
        )

        accepted_chunks = tuple(
            hit_by_key[(c.doc_id, c.chunk_id)]
            for c in validation.accepted_candidates
            if (c.doc_id, c.chunk_id) in hit_by_key
        )

        return LiveQueryOutput(
            policy_mode=self.policy_mode,
            semantic_class=semantic_class,
            chosen_consistency=chosen,
            embedding_latency_ms=embedding_latency_ms,
            retrieval_latency_ms=retrieval_latency_ms,
            validation_latency_ms=validation_latency_ms,
            total_latency_ms=total_latency_ms,
            measured_staleness_ms=max_staleness_ms,
            freshness_budget_ms=budget_ms,
            raw_hits_count=len(raw_hits),
            validation=validation,
            reward_breakdown=reward_breakdown,
            accepted_chunks=accepted_chunks,
        )