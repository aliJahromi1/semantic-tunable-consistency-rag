"""End-to-end semantic consistency simulation for RAG over abstract Milvus.

Models the Document -> Chunk -> Embedding -> ACL dependency chain using Common
Random Numbers (CRN) and evaluates static baselines, ablation variants,
RuleOnly, and the proposed HybridRuleLinUCB controller.

NOTE: Synthetic simulation only; results must not be reported as empirical
Milvus measurements.
"""
from __future__ import annotations

import argparse
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from linucb import (
    CONTEXT_FEATURE_DIM,
    DisjointLinUCB,
    HybridConsistencyController,
    extract_context_features,
)
from semantic_policy import (
    CLASS_ORDER,
    DocumentDependency,
    PostRetrievalValidator,
    RetrievalCandidate,
    SafetyRuleEngine,
    SemanticRequest,
    classify_semantic_requirements,
    compute_reward,
)
from simulation import (
    CONSISTENCY_LEVELS,
    QuerySample,
    percentile,
    simulate_query,
    write_csv,
)


POLICY_NAMES: tuple[str, ...] = (
    "Strong",
    "Strong+Validator",
    "Bounded",
    "Session",
    "Eventually",
    "LatencyOnlyLinUCB",
    "UnconstrainedLinUCB",
    "UnconstrainedLinUCB+Validator",
    "RuleOnly",
    "HybridRuleLinUCB",
)


@dataclass(frozen=True)
class CandidateSpec:
    """Common-random-number specification for a retrieved chunk candidate."""

    doc_id: str
    chunk_id: str
    relevance: float
    # If residual_staleness_ms > threshold, the corresponding anomaly occurs.
    # A negative threshold (-1.0) models an external IdP ACL revocation that
    # persists even under Strong consistency (0 ms Milvus visibility lag).
    acl_revocation_lag_ms: float | None = None
    version_change_lag_ms: float | None = None
    stale_is_deleted: bool = False
    stale_is_unpublished: bool = False
    embedding_drift_lag_ms: float | None = None


@dataclass(frozen=True)
class SemanticWorkloadEvent:
    query_id: int
    request: SemanticRequest
    dependencies: tuple[DocumentDependency, ...]
    semantic_class: str
    update_intensity: float
    base_latency_ms: float
    global_visibility_lag_ms: float
    session_visibility_lag_ms: float
    observed_global_lag_ms: float
    observed_session_lag_ms: float
    candidates: tuple[CandidateSpec, ...]
    total_relevant_docs: int


@dataclass(frozen=True)
class HybridQueryRecord:
    policy: str
    query_id: int
    semantic_class: str
    query_intent: str
    chosen_consistency: str
    base_latency_ms: float
    wait_time_ms: float
    total_latency_ms: float
    residual_staleness_ms: float
    freshness_budget_ms: float
    freshness_violation: bool
    raw_unauthorized_count: int
    raw_invalid_version_count: int
    raw_embedding_mismatch_count: int
    filtered_unauthorized: int
    filtered_invalid_version: int
    filtered_embedding_mismatch: int
    security_breach: bool
    integrity_breach: bool
    hard_freshness_violation: bool
    aborted: bool
    latency_utility: float
    freshness_score: float
    recall_at_k: float
    ndcg_at_k: float
    rag_quality_sim: float
    reward: float


def load_config(config_path: Path | None = None) -> dict[str, Any]:
    path = config_path or (Path(__file__).resolve().parent / "config.json")
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def materialize_candidates(
    specs: tuple[CandidateSpec, ...],
    residual_staleness_ms: float,
) -> tuple[list[RetrievalCandidate], int, int, int]:
    """Instantiate candidates given residual Milvus visibility staleness."""
    candidates: list[RetrievalCandidate] = []
    raw_unauth = 0
    raw_invalid_ver = 0
    raw_emb_mismatch = 0

    for spec in specs:
        unauth = (
            spec.acl_revocation_lag_ms is not None
            and residual_staleness_ms > spec.acl_revocation_lag_ms
        )
        stale_ver = (
            spec.version_change_lag_ms is not None
            and residual_staleness_ms > spec.version_change_lag_ms
        )
        emb_mismatch = (
            spec.embedding_drift_lag_ms is not None
            and residual_staleness_ms > spec.embedding_drift_lag_ms
        )

        if unauth:
            raw_unauth += 1
        if stale_ver:
            raw_invalid_ver += 1
        if emb_mismatch:
            raw_emb_mismatch += 1

        candidates.append(
            RetrievalCandidate(
                doc_id=spec.doc_id,
                chunk_id=spec.chunk_id,
                relevance=spec.relevance,
                authorized=not unauth,
                is_published=not (stale_ver and spec.stale_is_unpublished),
                is_deleted=stale_ver and spec.stale_is_deleted,
                version_matches=not stale_ver,
                embedding_hash_matches=not emb_mismatch,
            )
        )

    return candidates, raw_unauth, raw_invalid_ver, raw_emb_mismatch


def generate_semantic_workload(
    number_of_queries: int,
    update_intensity: float,
    seed: int,
    top_k: int = 5,
) -> list[SemanticWorkloadEvent]:
    """Generate a reproducible semantic RAG workload with Document->Chunk->Embedding->ACL events."""
    if number_of_queries <= 0:
        raise ValueError("number_of_queries must be positive")
    if not 0.0 <= update_intensity <= 1.0:
        raise ValueError("update_intensity must be between 0 and 1")
    if top_k <= 0:
        raise ValueError("top_k must be positive")

    rng = random.Random(seed)
    target_classes = ("C0", "C1", "C2", "C3")
    class_weights = (0.20, 0.35, 0.30, 0.15)
    intents = ("latest", "general", "historical")
    intent_weights = (0.40, 0.45, 0.15)

    events: list[SemanticWorkloadEvent] = []
    for qid in range(1, number_of_queries + 1):
        target_class = rng.choices(target_classes, weights=class_weights, k=1)[0]
        query_intent = rng.choices(intents, weights=intent_weights, k=1)[0]

        # Build dependent documents so Strictest Dependency Wins yields target_class
        docs: list[DocumentDependency] = [DocumentDependency(f"doc_{qid}_base")]
        requires_auth = False
        involves_revocation = False
        hard_freshness = False

        if target_class == "C1":
            docs.append(
                DocumentDependency(f"doc_{qid}_internal", is_periodically_updated=True)
            )
        elif target_class == "C2":
            docs.append(
                DocumentDependency(f"doc_{qid}_internal", is_periodically_updated=True)
            )
            docs.append(
                DocumentDependency(
                    f"doc_{qid}_ops",
                    is_frequently_updated=True,
                    is_time_critical=(query_intent == "latest"),
                )
            )
            hard_freshness = query_intent == "latest"
        elif target_class == "C3":
            requires_auth = True
            involves_revocation = rng.random() < 0.35
            docs.append(
                DocumentDependency(
                    f"doc_{qid}_sec",
                    is_security_sensitive=True,
                    is_time_critical=(query_intent == "latest"),
                )
            )
            hard_freshness = query_intent != "historical"

        request = SemanticRequest(
            query_intent=query_intent,
            requires_authorization=requires_auth,
            involves_access_revocation=involves_revocation,
            hard_freshness_constraint=hard_freshness,
            requested_version=f"v{rng.randint(1, 5)}" if query_intent == "historical" else None,
        )
        semantic_class = classify_semantic_requirements(request, docs)

        # Visibility-lag and latency model aligned with v0.1 scale
        mean_lag = 4.0 + 56.0 * update_intensity
        global_lag = max(0.0, rng.gauss(mean_lag, 0.35 * mean_lag + 1.0))
        session_lag = max(0.0, rng.gauss(0.45 * mean_lag, 0.20 * mean_lag + 0.5))
        base_latency = max(0.5, rng.gauss(8.0 + 5.0 * update_intensity, 1.5))

        # Noisy pre-retrieval telemetry observable by the controller
        observed_global_lag = max(0.0, global_lag + rng.gauss(0.0, 3.0))
        observed_session_lag = max(0.0, session_lag + rng.gauss(0.0, 2.0))

        # Candidate anomaly thresholds (CRN)
        specs: list[CandidateSpec] = []
        relevant_count = 0
        for c_idx in range(top_k):
            is_relevant = c_idx < max(1, top_k - 1)
            relevance = round(rng.uniform(0.65, 1.0), 3) if is_relevant else 0.0
            if relevance > 0.0:
                relevant_count += 1

            acl_lag: float | None = None
            if semantic_class == "C3":
                if rng.random() < 0.06 * (0.5 + update_intensity):
                    # External IdP revocation: unauthorized even at 0 ms Milvus lag
                    acl_lag = -1.0
                elif rng.random() < 0.30 * (0.3 + update_intensity):
                    acl_lag = rng.uniform(0.0, 25.0)
            elif rng.random() < 0.02 * update_intensity:
                acl_lag = rng.uniform(5.0, 60.0)

            ver_lag: float | None = None
            stale_deleted = False
            stale_unpub = False
            if query_intent != "historical":
                ver_prob_by_class = {
                    "C0": 0.08 * (0.2 + update_intensity),
                    "C1": 0.30 * (0.3 + update_intensity),
                    "C2": 0.45 * (0.3 + update_intensity),
                    "C3": 0.25 * (0.3 + update_intensity),
                }
                ver_range_by_class = {
                    "C0": (25.0, 90.0),
                    "C1": (10.0, 55.0),
                    "C2": (3.0, 35.0),
                    "C3": (0.0, 20.0),
                }
                if rng.random() < ver_prob_by_class[semantic_class]:
                    low, high = ver_range_by_class[semantic_class]
                    ver_lag = rng.uniform(low, high)
                    stale_deleted = rng.random() < 0.35
                    stale_unpub = (not stale_deleted) and (rng.random() < 0.25)

            emb_lag: float | None = None
            emb_prob_by_class = {
                "C0": 0.05 * (0.2 + update_intensity),
                "C1": 0.22 * (0.3 + update_intensity),
                "C2": 0.35 * (0.3 + update_intensity),
                "C3": 0.15 * (0.3 + update_intensity),
            }
            emb_range_by_class = {
                "C0": (30.0, 95.0),
                "C1": (12.0, 60.0),
                "C2": (5.0, 38.0),
                "C3": (0.0, 20.0),
            }
            if rng.random() < emb_prob_by_class[semantic_class]:
                low, high = emb_range_by_class[semantic_class]
                emb_lag = rng.uniform(low, high)

            specs.append(
                CandidateSpec(
                    doc_id=f"doc_{qid}_{c_idx}",
                    chunk_id=f"chunk_{qid}_{c_idx}",
                    relevance=relevance,
                    acl_revocation_lag_ms=acl_lag,
                    version_change_lag_ms=ver_lag,
                    stale_is_deleted=stale_deleted,
                    stale_is_unpublished=stale_unpub,
                    embedding_drift_lag_ms=emb_lag,
                )
            )

        events.append(
            SemanticWorkloadEvent(
                query_id=qid,
                request=request,
                dependencies=tuple(docs),
                semantic_class=semantic_class,
                update_intensity=update_intensity,
                base_latency_ms=base_latency,
                global_visibility_lag_ms=global_lag,
                session_visibility_lag_ms=session_lag,
                observed_global_lag_ms=observed_global_lag,
                observed_session_lag_ms=observed_session_lag,
                candidates=tuple(specs),
                total_relevant_docs=relevant_count,
            )
        )

    return events


def _evaluate_policy(
    policy_name: str,
    events: list[SemanticWorkloadEvent],
    bounded_staleness_ms: float,
    freshness_budgets_ms: dict[str, float],
    latency_slo_ms: float,
    reward_weights: tuple[float, float, float],
    alpha: float,
    top_k: int = 5,
) -> list[HybridQueryRecord]:
    safety_engine = SafetyRuleEngine()
    validator = PostRetrievalValidator()

    hybrid_controller: HybridConsistencyController | None = None
    unconstrained_bandit: DisjointLinUCB | None = None

    if policy_name == "HybridRuleLinUCB":
        hybrid_controller = HybridConsistencyController(
            safety_engine=safety_engine,
            bandit=DisjointLinUCB(feature_dim=CONTEXT_FEATURE_DIM, alpha=alpha),
        )
    elif policy_name in (
        "LatencyOnlyLinUCB",
        "UnconstrainedLinUCB",
        "UnconstrainedLinUCB+Validator",
    ):
        unconstrained_bandit = DisjointLinUCB(
            feature_dim=CONTEXT_FEATURE_DIM,
            alpha=alpha,
        )

    enforce_filtering = policy_name in (
        "Strong+Validator",
        "UnconstrainedLinUCB+Validator",
        "RuleOnly",
        "HybridRuleLinUCB",
    )
    records: list[HybridQueryRecord] = []

    for event in events:
        budget_ms = freshness_budgets_ms[event.semantic_class]
        context = extract_context_features(
            semantic_class=event.semantic_class,
            query_intent=event.request.query_intent,
            update_intensity=event.update_intensity,
            observed_global_lag_ms=event.observed_global_lag_ms,
            observed_session_lag_ms=event.observed_session_lag_ms,
            freshness_budget_ms=budget_ms,
            hard_freshness_constraint=event.request.hard_freshness_constraint,
        )

        if policy_name in CONSISTENCY_LEVELS:
            chosen = policy_name
        elif policy_name == "Strong+Validator":
            chosen = "Strong"
        elif policy_name == "RuleOnly":
            decision = safety_engine.evaluate(event.request, event.dependencies)
            chosen = decision.default_policy
        elif policy_name == "HybridRuleLinUCB":
            assert hybrid_controller is not None
            _, chosen = hybrid_controller.select_policy(
                event.request, event.dependencies, context
            )
        elif policy_name in (
            "LatencyOnlyLinUCB",
            "UnconstrainedLinUCB",
            "UnconstrainedLinUCB+Validator",
        ):
            assert unconstrained_bandit is not None
            bandit_ctx = (
                (
                    1.0, 0.0, 0.0, 0.0, 0.0, context[5], context[6], context[7],
                    context[8], context[9], 0.0, 0.0,
                )
                if policy_name == "LatencyOnlyLinUCB"
                else context
            )
            chosen = unconstrained_bandit.select_action(bandit_ctx, allowed_actions=None)
        else:
            raise ValueError(f"Unknown policy: {policy_name}")

        sample = QuerySample(
            query_id=event.query_id,
            semantic_class=event.semantic_class,
            query_intent=event.request.query_intent,
            base_latency_ms=event.base_latency_ms,
            global_visibility_lag_ms=event.global_visibility_lag_ms,
            session_visibility_lag_ms=event.session_visibility_lag_ms,
        )
        sim_res = simulate_query(
            sample,
            chosen,
            bounded_staleness_ms=bounded_staleness_ms,
            freshness_budgets_ms=freshness_budgets_ms,
        )

        candidates, raw_unauth, raw_invalid_ver, raw_emb_mismatch = (
            materialize_candidates(event.candidates, sim_res.residual_staleness_ms)
        )
        validation = validator.validate(
            candidates=candidates,
            residual_staleness_ms=sim_res.residual_staleness_ms,
            freshness_budget_ms=sim_res.freshness_budget_ms,
            request=event.request,
            enforce_filtering=enforce_filtering,
        )
        reward_info = compute_reward(
            total_latency_ms=sim_res.total_latency_ms,
            residual_staleness_ms=sim_res.residual_staleness_ms,
            freshness_budget_ms=sim_res.freshness_budget_ms,
            validation=validation,
            total_relevant_docs=event.total_relevant_docs,
            query_intent=event.request.query_intent,
            latency_slo_ms=latency_slo_ms,
            k=top_k,
            weights=reward_weights,
        )

        if policy_name == "HybridRuleLinUCB":
            assert hybrid_controller is not None
            hybrid_controller.update(chosen, context, reward_info.reward)
        elif policy_name in ("UnconstrainedLinUCB", "UnconstrainedLinUCB+Validator"):
            assert unconstrained_bandit is not None
            unconstrained_bandit.update(chosen, context, reward_info.reward)
        elif policy_name == "LatencyOnlyLinUCB":
            assert unconstrained_bandit is not None
            latency_ctx = (
                1.0, 0.0, 0.0, 0.0, 0.0, context[5], context[6], context[7],
                context[8], context[9], 0.0, 0.0,
            )
            unconstrained_bandit.update(chosen, latency_ctx, reward_info.latency_utility)

        records.append(
            HybridQueryRecord(
                policy=policy_name,
                query_id=event.query_id,
                semantic_class=event.semantic_class,
                query_intent=event.request.query_intent,
                chosen_consistency=chosen,
                base_latency_ms=round(sim_res.base_latency_ms, 4),
                wait_time_ms=round(sim_res.wait_time_ms, 4),
                total_latency_ms=round(sim_res.total_latency_ms, 4),
                residual_staleness_ms=round(sim_res.residual_staleness_ms, 4),
                freshness_budget_ms=round(sim_res.freshness_budget_ms, 4),
                freshness_violation=sim_res.freshness_violation,
                raw_unauthorized_count=raw_unauth,
                raw_invalid_version_count=raw_invalid_ver,
                raw_embedding_mismatch_count=raw_emb_mismatch,
                filtered_unauthorized=validation.filtered_unauthorized,
                filtered_invalid_version=validation.filtered_invalid_version,
                filtered_embedding_mismatch=validation.filtered_embedding_mismatch,
                security_breach=validation.security_breach,
                integrity_breach=validation.integrity_breach,
                hard_freshness_violation=validation.hard_freshness_violation,
                aborted=validation.aborted,
                latency_utility=round(reward_info.latency_utility, 6),
                freshness_score=round(reward_info.freshness_score, 6),
                recall_at_k=round(reward_info.recall_at_k, 6),
                ndcg_at_k=round(reward_info.ndcg_at_k, 6),
                rag_quality_sim=round(reward_info.rag_quality_sim, 6),
                reward=round(reward_info.reward, 6),
            )
        )

    return records


def summarize_hybrid_records(
    records: list[HybridQueryRecord],
    group_label_key: str = "policy",
    group_label_value: str | None = None,
) -> dict[str, Any]:
    if not records:
        raise ValueError("Cannot summarize empty records")

    n = len(records)
    latencies = [r.total_latency_ms for r in records]
    staleness = [r.residual_staleness_ms for r in records]

    summary: dict[str, Any] = {
        group_label_key: group_label_value or records[0].policy,
        "queries": n,
        "avg_latency_ms": round(sum(latencies) / n, 4),
        "p95_latency_ms": round(percentile(latencies, 95), 4),
        "p99_latency_ms": round(percentile(latencies, 99), 4),
        "avg_residual_staleness_ms": round(sum(staleness) / n, 4),
        "freshness_violation_rate": round(
            sum(r.freshness_violation for r in records) / n, 6
        ),
        "raw_unauthorized_query_rate": round(
            sum(r.raw_unauthorized_count > 0 for r in records) / n, 6
        ),
        "raw_version_mismatch_query_rate": round(
            sum(r.raw_invalid_version_count > 0 for r in records) / n, 6
        ),
        "raw_embedding_drift_query_rate": round(
            sum(r.raw_embedding_mismatch_count > 0 for r in records) / n, 6
        ),
        "filtered_candidates_total": sum(
            r.filtered_unauthorized
            + r.filtered_invalid_version
            + r.filtered_embedding_mismatch
            for r in records
        ),
        "security_breaches": sum(r.security_breach for r in records),
        "security_breach_rate": round(sum(r.security_breach for r in records) / n, 6),
        "integrity_breaches": sum(r.integrity_breach for r in records),
        "integrity_breach_rate": round(sum(r.integrity_breach for r in records) / n, 6),
        "hard_freshness_violations": sum(r.hard_freshness_violation for r in records),
        "aborts": sum(r.aborted for r in records),
        "abort_rate": round(sum(r.aborted for r in records) / n, 6),
        "avg_latency_utility": round(sum(r.latency_utility for r in records) / n, 6),
        "avg_freshness_score": round(sum(r.freshness_score for r in records) / n, 6),
        "avg_recall_at_k": round(sum(r.recall_at_k for r in records) / n, 6),
        "avg_ndcg_at_k": round(sum(r.ndcg_at_k for r in records) / n, 6),
        "avg_rag_quality_sim": round(sum(r.rag_quality_sim for r in records) / n, 6),
        "avg_reward": round(sum(r.reward for r in records) / n, 6),
    }
    return summary


def run_hybrid_experiment(
    events: list[SemanticWorkloadEvent],
    bounded_staleness_ms: float = 40.0,
    freshness_budgets_ms: dict[str, float] | None = None,
    latency_slo_ms: float = 50.0,
    reward_weights: tuple[float, float, float] = (0.25, 0.30, 0.45),
    alpha: float = 0.5,
    policies: tuple[str, ...] = POLICY_NAMES,
    top_k: int = 5,
) -> tuple[list[HybridQueryRecord], list[dict[str, Any]], list[dict[str, Any]]]:
    budgets = freshness_budgets_ms or {
        "C0": 250.0,
        "C1": 100.0,
        "C2": 40.0,
        "C3": 0.0,
    }
    all_records: list[HybridQueryRecord] = []
    summaries: list[dict[str, Any]] = []
    by_class_summaries: list[dict[str, Any]] = []

    for policy_name in policies:
        policy_records = _evaluate_policy(
            policy_name=policy_name,
            events=events,
            bounded_staleness_ms=bounded_staleness_ms,
            freshness_budgets_ms=budgets,
            latency_slo_ms=latency_slo_ms,
            reward_weights=reward_weights,
            alpha=alpha,
            top_k=top_k,
        )
        all_records.extend(policy_records)
        summaries.append(summarize_hybrid_records(policy_records))

        for cls in sorted(CLASS_ORDER, key=lambda c: CLASS_ORDER[c]):
            cls_records = [r for r in policy_records if r.semantic_class == cls]
            if cls_records:
                row = summarize_hybrid_records(cls_records)
                row_with_class = {"policy": policy_name, "semantic_class": cls}
                for key, value in row.items():
                    if key != "policy":
                        row_with_class[key] = value
                by_class_summaries.append(row_with_class)

    return all_records, summaries, by_class_summaries


def main() -> None:
    cfg = load_config()
    rw = cfg.get("reward_weights", {"latency": 0.25, "freshness": 0.30, "quality": 0.45})

    parser = argparse.ArgumentParser(
        description="Hybrid semantic consistency simulator (Rule + LinUCB)"
    )
    parser.add_argument("--queries", type=int, default=int(cfg.get("queries_per_policy", 1000)))
    parser.add_argument(
        "--update-intensity", type=float, default=float(cfg.get("update_intensity", 0.5))
    )
    parser.add_argument(
        "--bounded-staleness-ms",
        type=float,
        default=float(cfg.get("bounded_staleness_ms", 40.0)),
    )
    parser.add_argument(
        "--latency-slo-ms", type=float, default=float(cfg.get("latency_slo_ms", 50.0))
    )
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=int(cfg.get("seed", 42)))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    budgets = {k: float(v) for k, v in cfg["freshness_budgets_ms"].items()}
    weights = (float(rw["latency"]), float(rw["freshness"]), float(rw["quality"]))

    events = generate_semantic_workload(
        number_of_queries=args.queries,
        update_intensity=args.update_intensity,
        seed=args.seed,
    )
    all_records, summaries, by_class = run_hybrid_experiment(
        events=events,
        bounded_staleness_ms=args.bounded_staleness_ms,
        freshness_budgets_ms=budgets,
        latency_slo_ms=args.latency_slo_ms,
        reward_weights=weights,
        alpha=args.alpha,
    )

    write_csv(args.output_dir / "hybrid_details.csv", [asdict(r) for r in all_records])
    write_csv(args.output_dir / "hybrid_summary.csv", summaries)
    write_csv(args.output_dir / "hybrid_by_class.csv", by_class)

    print("Hybrid semantic RAG consistency simulation completed (SYNTHETIC DATA ONLY).")
    print(
        f"Queries={args.queries} | update_intensity={args.update_intensity:.2f} | "
        f"bounded={args.bounded_staleness_ms:.1f}ms | L_SLO={args.latency_slo_ms:.1f}ms | "
        f"alpha={args.alpha:.2f} | seed={args.seed}\n"
    )
    header = (
        f"{'Policy':<29} | {'AvgLat':>7} | {'P95Lat':>7} | {'Fresh':>5} | "
        f"{'Q_sim':>5} | {'SecBr':>5} | {'IntBr':>5} | {'Abort':>5} | {'Reward':>7}"
    )
    print(header)
    print("-" * len(header))
    for row in summaries:
        print(
            f"{row['policy']:<29} | "
            f"{row['avg_latency_ms']:>7.2f} | "
            f"{row['p95_latency_ms']:>7.2f} | "
            f"{row['avg_freshness_score']:>5.3f} | "
            f"{row['avg_rag_quality_sim']:>5.3f} | "
            f"{row['security_breaches']:>5d} | "
            f"{row['integrity_breaches']:>5d} | "
            f"{row['aborts']:>5d} | "
            f"{row['avg_reward']:>7.4f}"
        )
    print(f"\nCSV files saved under: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()