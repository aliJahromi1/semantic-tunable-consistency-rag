"""Semantic classification (C0-C3), rule-based safety engine, post-retrieval
validator, and hybrid reward calculation for RAG consistency simulation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence


CLASS_ORDER = {"C0": 0, "C1": 1, "C2": 2, "C3": 3}

DEFAULT_POLICY_BY_CLASS: dict[str, str] = {
    "C0": "Eventually",
    "C1": "Session",
    "C2": "Bounded",
    "C3": "Strong",
}

# Minimum-floor safe action spaces for hybrid bandit selection
ALLOWED_POLICIES_BY_CLASS: dict[str, tuple[str, ...]] = {
    "C0": ("Eventually", "Session", "Bounded", "Strong"),
    "C1": ("Session", "Bounded", "Strong"),
    "C2": ("Bounded", "Strong"),
    "C3": ("Strong",),
}


@dataclass(frozen=True)
class DocumentDependency:
    doc_id: str
    is_security_sensitive: bool = False
    is_time_critical: bool = False
    is_frequently_updated: bool = False
    is_periodically_updated: bool = False


@dataclass(frozen=True)
class SemanticRequest:
    query_intent: str = "general"  # "general" | "latest" | "historical"
    requires_authorization: bool = False
    involves_access_revocation: bool = False
    hard_freshness_constraint: bool = False
    requested_version: str | None = None


@dataclass(frozen=True)
class RetrievalCandidate:
    doc_id: str
    chunk_id: str
    relevance: float  # in [0.0, 1.0]
    authorized: bool = True
    is_published: bool = True
    is_deleted: bool = False
    version_matches: bool = True
    embedding_hash_matches: bool = True


@dataclass(frozen=True)
class SafetyDecision:
    semantic_class: str
    default_policy: str
    allowed_policies: tuple[str, ...]
    acl_check_mandatory: bool = True


@dataclass(frozen=True)
class ValidationOutcome:
    accepted_candidates: tuple[RetrievalCandidate, ...]
    filtered_unauthorized: int
    filtered_invalid_version: int
    filtered_embedding_mismatch: int
    security_breach: bool
    integrity_breach: bool
    hard_freshness_violation: bool
    aborted: bool

    @property
    def hard_constraint_violation(self) -> bool:
        return (
            self.security_breach
            or self.integrity_breach
            or self.hard_freshness_violation
            or self.aborted
        )


@dataclass(frozen=True)
class RewardBreakdown:
    latency_utility: float
    freshness_score: float
    rag_quality_sim: float
    recall_at_k: float
    ndcg_at_k: float
    reward: float
    hard_constraint_violation: bool


def classify_semantic_requirements(
    request: SemanticRequest,
    documents: Sequence[DocumentDependency],
) -> str:
    """Assign C0-C3 using Strictest Dependency Wins with mandatory security override."""
    if request.requires_authorization or request.involves_access_revocation:
        return "C3"

    required_class = "C0"
    for doc in documents:
        if doc.is_security_sensitive:
            return "C3"
        if doc.is_time_critical or doc.is_frequently_updated:
            required_class = max(required_class, "C2", key=lambda c: CLASS_ORDER[c])
        elif doc.is_periodically_updated:
            required_class = max(required_class, "C1", key=lambda c: CLASS_ORDER[c])

    return required_class


class SafetyRuleEngine:
    """Masks unsafe consistency policies before action selection."""

    def evaluate(
        self,
        request: SemanticRequest,
        documents: Sequence[DocumentDependency],
    ) -> SafetyDecision:
        semantic_class = classify_semantic_requirements(request, documents)
        return SafetyDecision(
            semantic_class=semantic_class,
            default_policy=DEFAULT_POLICY_BY_CLASS[semantic_class],
            allowed_policies=ALLOWED_POLICIES_BY_CLASS[semantic_class],
            acl_check_mandatory=True,
        )


class PostRetrievalValidator:
    """Validates ACL, publication/deletion state, version compatibility, and
    chunk-embedding integrity before retrieved chunks reach the LLM.
    """

    def validate(
        self,
        candidates: Sequence[RetrievalCandidate],
        residual_staleness_ms: float,
        freshness_budget_ms: float,
        request: SemanticRequest,
        enforce_filtering: bool = True,
    ) -> ValidationOutcome:
        accepted: list[RetrievalCandidate] = []
        filtered_unauthorized = 0
        filtered_invalid_version = 0
        filtered_embedding_mismatch = 0
        security_breach = False
        integrity_breach = False

        for item in candidates:
            is_invalid_version = (
                (not item.is_published) or item.is_deleted or (not item.version_matches)
            )
            if not item.authorized:
                if enforce_filtering:
                    filtered_unauthorized += 1
                    continue
                security_breach = True
            if is_invalid_version:
                if enforce_filtering:
                    filtered_invalid_version += 1
                    continue
                integrity_breach = True
            if not item.embedding_hash_matches:
                if enforce_filtering:
                    filtered_embedding_mismatch += 1
                    continue
                integrity_breach = True
            accepted.append(item)

        # Historical requests are validated against their requested version,
        # not against latest-version staleness lag.
        if request.query_intent == "historical":
            hard_freshness_violation = False
        else:
            hard_freshness_violation = (
                request.hard_freshness_constraint
                and residual_staleness_ms > freshness_budget_ms
            )

        aborted = security_breach or integrity_breach or hard_freshness_violation
        final_candidates = () if aborted else tuple(accepted)

        return ValidationOutcome(
            accepted_candidates=final_candidates,
            filtered_unauthorized=filtered_unauthorized,
            filtered_invalid_version=filtered_invalid_version,
            filtered_embedding_mismatch=filtered_embedding_mismatch,
            security_breach=security_breach,
            integrity_breach=integrity_breach,
            hard_freshness_violation=hard_freshness_violation,
            aborted=aborted,
        )


def compute_rag_quality_sim(
    accepted_candidates: Sequence[RetrievalCandidate],
    total_relevant_docs: int,
    k: int = 5,
) -> tuple[float, float, float]:
    """Compute (recall_at_k, ndcg_at_k, Q_t_sim) from post-validation top-k."""
    if k <= 0:
        raise ValueError("k must be positive")
    if total_relevant_docs <= 0:
        return 0.0, 0.0, 0.0

    top_k = accepted_candidates[:k]
    relevant_retrieved = sum(1 for item in top_k if item.relevance > 0.0)
    recall_at_k = min(1.0, relevant_retrieved / total_relevant_docs)

    dcg = sum(
        max(0.0, min(1.0, item.relevance)) / math.log2(rank + 1)
        for rank, item in enumerate(top_k, start=1)
    )
    ideal_count = min(k, total_relevant_docs)
    ideal_dcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_count + 1))
    ndcg_at_k = (dcg / ideal_dcg) if ideal_dcg > 0.0 else 0.0

    q_sim = 0.5 * recall_at_k + 0.5 * ndcg_at_k
    return recall_at_k, ndcg_at_k, q_sim


def compute_reward(
    total_latency_ms: float,
    residual_staleness_ms: float,
    freshness_budget_ms: float,
    validation: ValidationOutcome,
    total_relevant_docs: int,
    query_intent: str = "general",
    latency_slo_ms: float = 50.0,
    k: int = 5,
    weights: tuple[float, float, float] = (0.25, 0.30, 0.45),
) -> RewardBreakdown:
    """Compute hybrid reward R_t with hard constraint override (-1.0)."""
    if latency_slo_ms <= 0.0:
        raise ValueError("latency_slo_ms must be positive")

    u_l = math.exp(-max(0.0, total_latency_ms) / latency_slo_ms)

    if query_intent == "historical":
        f_t = 1.0 if not validation.integrity_breach else 0.0
    elif freshness_budget_ms == 0.0:
        f_t = 1.0 if residual_staleness_ms == 0.0 else 0.0
    else:
        f_t = max(0.0, 1.0 - (residual_staleness_ms / freshness_budget_ms))

    recall_k, ndcg_k, q_sim = compute_rag_quality_sim(
        validation.accepted_candidates,
        total_relevant_docs=total_relevant_docs,
        k=k,
    )

    if validation.hard_constraint_violation:
        reward = -1.0
    else:
        w_l, w_f, w_q = weights
        reward = w_l * u_l + w_f * f_t + w_q * q_sim

    return RewardBreakdown(
        latency_utility=u_l,
        freshness_score=f_t,
        rag_quality_sim=q_sim,
        recall_at_k=recall_k,
        ndcg_at_k=ndcg_k,
        reward=reward,
        hard_constraint_violation=validation.hard_constraint_violation,
    )