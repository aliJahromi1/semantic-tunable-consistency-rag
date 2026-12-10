"""Concurrent multi-seed empirical benchmark against live Milvus 3.0.7 + SQLite Registry.

Supports both Phase 2-B neural embeddings (sentence-transformers/all-MiniLM-L6-v2,
384-dim on realistic English enterprise documents) and Phase 2-A deterministic vectors.

Measures real Milvus retrieval latency, query embedding latency (reported separately),
post-retrieval validation latency, real version staleness under process-isolated
concurrent upserts/ACL revocations, Recall@K, NDCG@K, safety breaches, aborts,
and hybrid reward across multiple seeds and write rates.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
import platform
import random
import statistics
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pymilvus

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for p in (str(HERE), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from english_corpus import (
    CLASSES,
    EnglishCorpusDoc,
    build_english_corpus,
    render_revision_text,
)
from live_pipeline import LiveRAGPipeline
from milvus_store import (
    DeterministicEmbedder,
    EmbeddingProvider,
    MilvusChunk,
    MilvusRAGStore,
    SentenceTransformerEmbedder,
    make_embedding_hash,
)
from registry import AuthoritativeRegistry
from semantic_policy import DocumentDependency, SemanticRequest
from simulation import percentile, write_csv


BENCHMARK_POLICIES: tuple[str, ...] = (
    "Strong",
    "Strong+Validator",
    "Bounded",
    "Session",
    "Eventually",
    "UnconstrainedLinUCB",
    "UnconstrainedLinUCB+Validator",
    "RuleOnly",
    "HybridRuleLinUCB",
)


@dataclass(frozen=True)
class ScheduledQuery:
    query_id: int
    cluster_id: int
    semantic_class: str
    query_text: str
    user_id: str
    request: SemanticRequest
    dependencies: tuple[DocumentDependency, ...]
    relevant_doc_ids: tuple[str, ...]
    issue_session_write: bool
    session_target_doc_id: str | None


@dataclass(frozen=True)
class LiveBenchmarkRecord:
    write_rate_per_sec: float
    seed: int
    policy: str
    query_id: int
    semantic_class: str
    query_intent: str
    chosen_consistency: str
    embedding_latency_ms: float
    retrieval_latency_ms: float
    validation_latency_ms: float
    total_latency_ms: float
    measured_staleness_ms: float
    freshness_budget_ms: float
    raw_hits_count: int
    accepted_hits_count: int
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


def build_synthetic_corpus(
    clusters_per_class: int = 10, docs_per_cluster: int = 2
) -> tuple[list[EnglishCorpusDoc], dict[int, tuple[str, str]]]:
    """Fallback synthetic token corpus for DeterministicEmbedder."""
    docs: list[EnglishCorpusDoc] = []
    queries_by_cluster: dict[int, tuple[str, str]] = {}
    cluster_id = 0
    for cls in CLASSES:
        for local_idx in range(clusters_per_class):
            q = (
                f"cluster_{cluster_id:02d} topic_{cls.lower()}_{local_idx:02d} "
                f"domain_{cls.lower()} latest status"
            )
            queries_by_cluster[cluster_id] = (q, q)
            for member in range(docs_per_cluster):
                doc_id = f"{cls.lower()}_cl{cluster_id:02d}_d{member}"
                topic_tokens = (
                    f"cluster_{cluster_id:02d} topic_{cls.lower()}_{local_idx:02d} "
                    f"domain_{cls.lower()} item_{cluster_id:02d}_{member}"
                )
                base_text = (
                    f"{topic_tokens} authoritative knowledge entry for class {cls} "
                    f"cluster {cluster_id} document {member}"
                )
                docs.append(
                    EnglishCorpusDoc(
                        doc_id=doc_id,
                        cluster_id=cluster_id,
                        topic_id=f"cl{cluster_id:02d}",
                        semantic_class=cls,
                        base_text=base_text,
                        revision_template="rev {ver} update {n1}",
                    )
                )
            cluster_id += 1
    return docs, queries_by_cluster


def precompute_corpus_vectors(
    corpus: list[EnglishCorpusDoc],
    embedder: EmbeddingProvider,
    revision_slots: int = 8,
) -> tuple[dict[str, list[float]], dict[str, list[tuple[str, list[float]]]]]:
    """Precompute base embeddings and a cyclic pool of realistic revision embeddings.

    Avoids loading PyTorch/SentenceTransformer inside the spawned writer process
    so concurrent write pacing stays accurate and CPU/RAM contention is minimized.
    """
    base_texts = [doc.base_text for doc in corpus]
    base_vecs = embedder.embed_batch(base_texts, batch_size=64)
    base_vectors = {doc.doc_id: vec for doc, vec in zip(corpus, base_vecs)}

    rev_texts: list[str] = []
    rev_keys: list[str] = []
    for doc in corpus:
        for slot in range(1, revision_slots + 1):
            rev_texts.append(render_revision_text(doc, slot))
            rev_keys.append(doc.doc_id)

    rev_vecs = embedder.embed_batch(rev_texts, batch_size=64)
    revision_pool: dict[str, list[tuple[str, list[float]]]] = {
        doc.doc_id: [] for doc in corpus
    }
    for doc_id, text, vec in zip(rev_keys, rev_texts, rev_vecs):
        revision_pool[doc_id].append((text, vec))

    return base_vectors, revision_pool


def build_query_schedule(
    corpus: list[EnglishCorpusDoc],
    queries_by_cluster: dict[int, tuple[str, str]],
    num_queries: int,
    seed: int,
) -> list[ScheduledQuery]:
    """Generate a reproducible query schedule shared identically across all policies."""
    rng = random.Random(seed)
    by_class: dict[str, list[int]] = {c: [] for c in CLASSES}
    docs_by_cluster: dict[int, list[EnglishCorpusDoc]] = {}
    for doc in corpus:
        docs_by_cluster.setdefault(doc.cluster_id, []).append(doc)
        if doc.cluster_id not in by_class[doc.semantic_class]:
            by_class[doc.semantic_class].append(doc.cluster_id)

    class_weights = (0.20, 0.35, 0.30, 0.15)
    schedule: list[ScheduledQuery] = []

    for qid in range(1, num_queries + 1):
        cls = rng.choices(CLASSES, weights=class_weights, k=1)[0]
        cluster_id = rng.choice(by_class[cls])
        cluster_docs = docs_by_cluster[cluster_id]
        relevant_ids = tuple(d.doc_id for d in cluster_docs)
        query_text = rng.choice(queries_by_cluster[cluster_id])

        deps: list[DocumentDependency] = []
        requires_auth = False
        involves_revocation = False
        hard_freshness = False
        intent = "general"
        issue_session_write = False
        session_target: str | None = None

        if cls == "C0":
            deps = [DocumentDependency(d.doc_id) for d in cluster_docs]
            intent = "general"
        elif cls == "C1":
            deps = [
                DocumentDependency(d.doc_id, is_periodically_updated=True)
                for d in cluster_docs
            ]
            intent = "general"
            if rng.random() < 0.35:
                issue_session_write = True
                session_target = cluster_docs[0].doc_id
        elif cls == "C2":
            deps = [
                DocumentDependency(
                    d.doc_id,
                    is_frequently_updated=True,
                    is_time_critical=True,
                )
                for d in cluster_docs
            ]
            intent = "latest"
            hard_freshness = True
        else:  # C3
            deps = [
                DocumentDependency(
                    d.doc_id,
                    is_security_sensitive=True,
                    is_time_critical=True,
                )
                for d in cluster_docs
            ]
            intent = "latest"
            requires_auth = True
            involves_revocation = rng.random() < 0.30
            hard_freshness = True

        schedule.append(
            ScheduledQuery(
                query_id=qid,
                cluster_id=cluster_id,
                semantic_class=cls,
                query_text=query_text,
                user_id="alice",
                request=SemanticRequest(
                    query_intent=intent,
                    requires_authorization=requires_auth,
                    involves_access_revocation=involves_revocation,
                    hard_freshness_constraint=hard_freshness,
                ),
                dependencies=tuple(deps),
                relevant_doc_ids=relevant_ids,
                issue_session_write=issue_session_write,
                session_target_doc_id=session_target,
            )
        )
    return schedule


def _mutation_worker_process(
    uri: str,
    collection_name: str,
    dim: int,
    model_name: str,
    registry_db_path: str,
    corpus: list[EnglishCorpusDoc],
    revision_pool: dict[str, list[tuple[str, list[float]]]],
    write_rate_per_sec: float,
    seed: int,
    ready_event: Any,
    stop_event: Any,
    stats_queue: Any,
) -> None:
    """Runs in a dedicated OS process so PyMilvus GlobalCache.collection_ts
    is completely isolated from the reader's Session consistency cache.
    """
    writer_store = MilvusRAGStore(uri=uri, collection_name=collection_name, dim=dim)
    registry = AuthoritativeRegistry(registry_db_path)
    rng = random.Random(seed)

    corpus_by_class: dict[str, list[EnglishCorpusDoc]] = {c: [] for c in CLASSES}
    for doc in corpus:
        corpus_by_class[doc.semantic_class].append(doc)

    upserts = 0
    acl_toggles = 0
    errors: list[str] = []

    ready_event.set()
    try:
        if write_rate_per_sec <= 0.0:
            return
        interval_sec = 1.0 / write_rate_per_sec
        class_choices = ("C0", "C1", "C2", "C3")
        class_weights = (0.05, 0.25, 0.55, 0.15)

        while not stop_event.is_set():
            t0 = time.perf_counter()
            try:
                cls = rng.choices(class_choices, weights=class_weights, k=1)[0]
                doc = rng.choice(corpus_by_class[cls])

                if cls == "C3" and rng.random() < 0.45:
                    currently_allowed = registry.is_authorized(doc.doc_id, "alice")
                    registry.set_acl(
                        doc.doc_id, "alice", authorized=not currently_allowed
                    )
                    acl_toggles += 1
                else:
                    new_ver = registry.allocate_next_version(doc.doc_id, start_version=1)
                    pool = revision_pool[doc.doc_id]
                    new_text, new_vec = pool[(new_ver - 2) % len(pool)]
                    new_hash = make_embedding_hash(new_text, new_ver, model_name)
                    now_ms = int(time.time() * 1000)

                    chunk = MilvusChunk(
                        doc_id=doc.doc_id,
                        chunk_id="c0",
                        version=new_ver,
                        semantic_class=doc.semantic_class,
                        content_text=new_text,
                        embedding_hash=new_hash,
                        embedding=new_vec,
                        is_published=True,
                        is_deleted=False,
                        published_ts_ms=now_ms,
                    )
                    # 1. Upsert into Milvus first
                    writer_store.upsert_chunks([chunk])
                    # 2. Commit authoritative state immediately upon Milvus ack
                    ack_ms = int(time.time() * 1000)
                    registry.upsert_document(
                        doc_id=doc.doc_id,
                        semantic_class=doc.semantic_class,
                        current_version=new_ver,
                        expected_embedding_hash=new_hash,
                        is_published=True,
                        is_deleted=False,
                        updated_ts_ms=ack_ms,
                    )
                    upserts += 1
            except Exception as exc:
                if len(errors) < 20:
                    errors.append(str(exc))

            elapsed = time.perf_counter() - t0
            sleep_for = interval_sec - elapsed
            if sleep_for > 0:
                stop_event.wait(sleep_for)
    finally:
        writer_store.close()
        registry.close()
        stats_queue.put((upserts, acl_toggles, errors))


class ConcurrentMutationWorker:
    """Process-isolated background writer for clean Session consistency isolation."""

    def __init__(
        self,
        uri: str,
        collection_name: str,
        dim: int,
        model_name: str,
        registry_db_path: Path,
        corpus: list[EnglishCorpusDoc],
        revision_pool: dict[str, list[tuple[str, list[float]]]],
        write_rate_per_sec: float,
        seed: int,
    ) -> None:
        self._ctx = multiprocessing.get_context("spawn")
        self._ready_event = self._ctx.Event()
        self._stop_event = self._ctx.Event()
        self._stats_queue = self._ctx.Queue()
        self._proc = self._ctx.Process(
            target=_mutation_worker_process,
            args=(
                uri,
                collection_name,
                dim,
                model_name,
                str(registry_db_path),
                corpus,
                revision_pool,
                float(write_rate_per_sec),
                int(seed),
                self._ready_event,
                self._stop_event,
                self._stats_queue,
            ),
            daemon=True,
        )
        self.upserts_completed: int = 0
        self.acl_toggles_completed: int = 0
        self.errors: list[str] = []

    def start(self, ready_timeout_sec: float = 20.0) -> None:
        self._proc.start()
        self._ready_event.wait(timeout=ready_timeout_sec)

    def stop(self) -> None:
        self._stop_event.set()
        self._proc.join(timeout=15.0)
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=5.0)
        try:
            self.upserts_completed, self.acl_toggles_completed, self.errors = (
                self._stats_queue.get(timeout=5.0)
            )
        except Exception:
            pass


def summarize_live_records(
    records: list[LiveBenchmarkRecord],
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if not records:
        raise ValueError("Cannot summarize empty records")
    n = len(records)
    emb_lats = [r.embedding_latency_ms for r in records]
    ret_lats = [r.retrieval_latency_ms for r in records]
    tot_lats = [r.total_latency_ms for r in records]
    stales = [r.measured_staleness_ms for r in records]

    arm_counts = {
        lvl: sum(1 for r in records if r.chosen_consistency == lvl)
        for lvl in ("Strong", "Bounded", "Session", "Eventually")
    }
    row: dict[str, Any] = {
        "write_rate_per_sec": records[0].write_rate_per_sec,
        "seed": records[0].seed,
        "policy": records[0].policy,
    }
    if extra:
        row.update(extra)

    row.update(
        {
            "queries": n,
            "avg_embedding_ms": round(sum(emb_lats) / n, 4),
            "avg_retrieval_ms": round(sum(ret_lats) / n, 4),
            "p95_retrieval_ms": round(percentile(ret_lats, 95), 4),
            "avg_total_latency_ms": round(sum(tot_lats) / n, 4),
            "p95_total_latency_ms": round(percentile(tot_lats, 95), 4),
            "avg_validation_ms": round(
                sum(r.validation_latency_ms for r in records) / n, 4
            ),
            "avg_staleness_ms": round(sum(stales) / n, 4),
            "stale_queries": sum(1 for r in records if r.measured_staleness_ms > 0.0),
            "filtered_unauthorized_total": sum(r.filtered_unauthorized for r in records),
            "filtered_invalid_version_total": sum(
                r.filtered_invalid_version for r in records
            ),
            "security_breaches": sum(r.security_breach for r in records),
            "integrity_breaches": sum(r.integrity_breach for r in records),
            "hard_freshness_violations": sum(
                r.hard_freshness_violation for r in records
            ),
            "aborts": sum(r.aborted for r in records),
            "avg_freshness_score": round(
                sum(r.freshness_score for r in records) / n, 6
            ),
            "avg_recall_at_k": round(sum(r.recall_at_k for r in records) / n, 6),
            "avg_ndcg_at_k": round(sum(r.ndcg_at_k for r in records) / n, 6),
            "avg_rag_quality_sim": round(
                sum(r.rag_quality_sim for r in records) / n, 6
            ),
            "avg_reward": round(sum(r.reward for r in records) / n, 6),
            "pulls_strong": arm_counts["Strong"],
            "pulls_bounded": arm_counts["Bounded"],
            "pulls_session": arm_counts["Session"],
            "pulls_eventually": arm_counts["Eventually"],
        }
    )
    return row


def _mean_std(vals: list[float]) -> tuple[float, float]:
    if not vals:
        return 0.0, 0.0
    m = statistics.mean(vals)
    s = statistics.stdev(vals) if len(vals) > 1 else 0.0
    return m, s


def aggregate_live_runs(run_summaries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Aggregate per-seed live runs into mean ± std per (write_rate, policy)."""
    grouped: dict[tuple[float, str], list[dict[str, Any]]] = {}
    for row in run_summaries:
        key = (float(row["write_rate_per_sec"]), str(row["policy"]))
        grouped.setdefault(key, []).append(row)

    agg_rows: list[dict[str, Any]] = []
    write_rates = sorted({k[0] for k in grouped})
    for wr in write_rates:
        for policy in BENCHMARK_POLICIES:
            rows = grouped.get((wr, policy), [])
            if not rows:
                continue
            emb_m, emb_s = _mean_std([float(r["avg_embedding_ms"]) for r in rows])
            ret_m, ret_s = _mean_std([float(r["avg_retrieval_ms"]) for r in rows])
            p95_m, p95_s = _mean_std([float(r["p95_retrieval_ms"]) for r in rows])
            val_m, val_s = _mean_std([float(r["avg_validation_ms"]) for r in rows])
            rec_m, rec_s = _mean_std([float(r["avg_recall_at_k"]) for r in rows])
            ndcg_m, ndcg_s = _mean_std([float(r["avg_ndcg_at_k"]) for r in rows])
            q_m, q_s = _mean_std([float(r["avg_rag_quality_sim"]) for r in rows])
            rew_m, rew_s = _mean_std([float(r["avg_reward"]) for r in rows])
            agg_rows.append(
                {
                    "write_rate_per_sec": wr,
                    "policy": policy,
                    "num_seeds": len(rows),
                    "total_queries": sum(int(r["queries"]) for r in rows),
                    "avg_embedding_ms_mean": round(emb_m, 4),
                    "avg_embedding_ms_std": round(emb_s, 4),
                    "avg_retrieval_ms_mean": round(ret_m, 4),
                    "avg_retrieval_ms_std": round(ret_s, 4),
                    "p95_retrieval_ms_mean": round(p95_m, 4),
                    "p95_retrieval_ms_std": round(p95_s, 4),
                    "avg_validation_ms_mean": round(val_m, 4),
                    "avg_validation_ms_std": round(val_s, 4),
                    "stale_queries_total": sum(int(r["stale_queries"]) for r in rows),
                    "security_breaches_total": sum(
                        int(r["security_breaches"]) for r in rows
                    ),
                    "integrity_breaches_total": sum(
                        int(r["integrity_breaches"]) for r in rows
                    ),
                    "aborts_total": sum(int(r["aborts"]) for r in rows),
                    "avg_recall_at_k_mean": round(rec_m, 6),
                    "avg_recall_at_k_std": round(rec_s, 6),
                    "avg_ndcg_at_k_mean": round(ndcg_m, 6),
                    "avg_ndcg_at_k_std": round(ndcg_s, 6),
                    "avg_rag_quality_sim_mean": round(q_m, 6),
                    "avg_rag_quality_sim_std": round(q_s, 6),
                    "avg_reward_mean": round(rew_m, 6),
                    "avg_reward_std": round(rew_s, 6),
                    "pulls_strong_total": sum(int(r["pulls_strong"]) for r in rows),
                    "pulls_bounded_total": sum(int(r["pulls_bounded"]) for r in rows),
                    "pulls_session_total": sum(int(r["pulls_session"]) for r in rows),
                    "pulls_eventually_total": sum(
                        int(r["pulls_eventually"]) for r in rows
                    ),
                }
            )
    return agg_rows


def run_policy_live(
    policy_name: str,
    uri: str,
    embedder: EmbeddingProvider,
    corpus: list[EnglishCorpusDoc],
    base_vectors: dict[str, list[float]],
    revision_pool: dict[str, list[tuple[str, list[float]]]],
    schedule: list[ScheduledQuery],
    freshness_budgets_ms: dict[str, float],
    latency_slo_ms: float,
    write_rate_per_sec: float,
    alpha: float,
    min_pulls_per_arm: int,
    seed: int,
    top_k: int = 5,
) -> tuple[list[LiveBenchmarkRecord], dict[str, Any]]:
    collection_name = f"rag_bench_{policy_name.lower().replace('+', '_')}"
    doc_lookup = {d.doc_id: d for d in corpus}

    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = Path(tmp_dir) / "registry.db"
        registry = AuthoritativeRegistry(db_path)
        store = MilvusRAGStore(uri=uri, collection_name=collection_name, dim=embedder.dim)
        store.ensure_collection(recreate=True)

        pipeline = LiveRAGPipeline(
            store=store,
            registry=registry,
            embedder=embedder,
            policy_mode=policy_name,
            freshness_budgets_ms=freshness_budgets_ms,
            latency_slo_ms=latency_slo_ms,
            alpha=alpha,
            min_pulls_per_arm=min_pulls_per_arm,
        )

        # Initial deterministic ingestion using precomputed vectors
        initial_chunks: list[MilvusChunk] = []
        now_ms = int(time.time() * 1000)
        for doc in corpus:
            h = make_embedding_hash(doc.base_text, 1, embedder.model_name)
            vec = base_vectors[doc.doc_id]
            registry.upsert_document(
                doc_id=doc.doc_id,
                semantic_class=doc.semantic_class,
                current_version=1,
                expected_embedding_hash=h,
                is_published=True,
                is_deleted=False,
                updated_ts_ms=now_ms,
            )
            if doc.semantic_class == "C3":
                registry.set_acl(
                    doc.doc_id, "alice", authorized=True, updated_ts_ms=now_ms
                )
            initial_chunks.append(
                MilvusChunk(
                    doc_id=doc.doc_id,
                    chunk_id="c0",
                    version=1,
                    semantic_class=doc.semantic_class,
                    content_text=doc.base_text,
                    embedding_hash=h,
                    embedding=vec,
                    is_published=True,
                    is_deleted=False,
                    published_ts_ms=now_ms,
                )
            )
        store.upsert_chunks(initial_chunks)
        store.flush()

        # Warm up search path and embedder
        warmup_vec = embedder.embed(schedule[0].query_text)
        _ = store.search(warmup_vec, top_k=top_k, consistency_level="Strong")

        worker = ConcurrentMutationWorker(
            uri=uri,
            collection_name=collection_name,
            dim=embedder.dim,
            model_name=embedder.model_name,
            registry_db_path=db_path,
            corpus=corpus,
            revision_pool=revision_pool,
            write_rate_per_sec=write_rate_per_sec,
            seed=seed + 1000,
        )
        worker.start()
        time.sleep(0.20)

        records: list[LiveBenchmarkRecord] = []
        update_hint = min(1.0, write_rate_per_sec / 25.0)
        try:
            for item in schedule:
                # Session-local write on the reader client for selected C1 queries
                if item.issue_session_write and item.session_target_doc_id is not None:
                    doc = doc_lookup[item.session_target_doc_id]
                    new_ver = registry.allocate_next_version(doc.doc_id, start_version=1)
                    pool = revision_pool[doc.doc_id]
                    new_text, new_vec = pool[(new_ver - 2) % len(pool)]
                    new_hash = make_embedding_hash(new_text, new_ver, embedder.model_name)
                    chunk = MilvusChunk(
                        doc_id=doc.doc_id,
                        chunk_id="c0",
                        version=new_ver,
                        semantic_class=doc.semantic_class,
                        content_text=new_text,
                        embedding_hash=new_hash,
                        embedding=new_vec,
                        is_published=True,
                        is_deleted=False,
                        published_ts_ms=int(time.time() * 1000),
                    )
                    store.upsert_chunks([chunk])
                    registry.upsert_document(
                        doc_id=doc.doc_id,
                        semantic_class=doc.semantic_class,
                        current_version=new_ver,
                        expected_embedding_hash=new_hash,
                        is_published=True,
                        is_deleted=False,
                        updated_ts_ms=int(time.time() * 1000),
                    )

                out = pipeline.query(
                    query_text=item.query_text,
                    user_id=item.user_id,
                    request=item.request,
                    dependencies=item.dependencies,
                    relevant_doc_ids=set(item.relevant_doc_ids),
                    top_k=top_k,
                    update_intensity_hint=update_hint,
                )
                records.append(
                    LiveBenchmarkRecord(
                        write_rate_per_sec=write_rate_per_sec,
                        seed=seed,
                        policy=policy_name,
                        query_id=item.query_id,
                        semantic_class=out.semantic_class,
                        query_intent=item.request.query_intent,
                        chosen_consistency=out.chosen_consistency,
                        embedding_latency_ms=round(out.embedding_latency_ms, 4),
                        retrieval_latency_ms=round(out.retrieval_latency_ms, 4),
                        validation_latency_ms=round(out.validation_latency_ms, 4),
                        total_latency_ms=round(out.total_latency_ms, 4),
                        measured_staleness_ms=round(out.measured_staleness_ms, 4),
                        freshness_budget_ms=round(out.freshness_budget_ms, 4),
                        raw_hits_count=out.raw_hits_count,
                        accepted_hits_count=len(out.accepted_chunks),
                        filtered_unauthorized=out.validation.filtered_unauthorized,
                        filtered_invalid_version=out.validation.filtered_invalid_version,
                        filtered_embedding_mismatch=out.validation.filtered_embedding_mismatch,
                        security_breach=out.validation.security_breach,
                        integrity_breach=out.validation.integrity_breach,
                        hard_freshness_violation=out.validation.hard_freshness_violation,
                        aborted=out.validation.aborted,
                        latency_utility=round(out.reward_breakdown.latency_utility, 6),
                        freshness_score=round(out.reward_breakdown.freshness_score, 6),
                        recall_at_k=round(out.reward_breakdown.recall_at_k, 6),
                        ndcg_at_k=round(out.reward_breakdown.ndcg_at_k, 6),
                        rag_quality_sim=round(out.reward_breakdown.rag_quality_sim, 6),
                        reward=round(out.reward_breakdown.reward, 6),
                    )
                )
        finally:
            worker.stop()
            store.drop_collection()
            store.close()
            registry.close()

        summary = summarize_live_records(
            records,
            extra={
                "bg_upserts": worker.upserts_completed,
                "bg_acl_toggles": worker.acl_toggles_completed,
                "bg_errors": len(worker.errors),
            },
        )
        return records, summary


def _parse_int_list(raw: str) -> list[int]:
    return [int(x.strip()) for x in raw.split(",") if x.strip()]


def _parse_float_list(raw: str) -> list[float]:
    return [float(x.strip()) for x in raw.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-seed empirical RAG consistency benchmark on live Milvus 3.0.7"
    )
    parser.add_argument("--uri", type=str, default="http://127.0.0.1:19530")
    parser.add_argument(
        "--embedder",
        type=str,
        choices=("minilm", "deterministic"),
        default="minilm",
    )
    parser.add_argument("--queries", type=int, default=300)
    parser.add_argument("--write-rates", type=str, default="10,25")
    parser.add_argument("--seeds", type=str, default="42,43,44")
    parser.add_argument("--c2-budget-ms", type=float, default=500.0)
    parser.add_argument("--latency-slo-ms", type=float, default=15.0)
    parser.add_argument("--alpha", type=float, default=0.5)
    parser.add_argument("--min-pulls-per-arm", type=int, default=1)
    parser.add_argument(
        "--output-dir", type=Path, default=ROOT / "results" / "milvus_live_minilm"
    )
    args = parser.parse_args()

    seeds = _parse_int_list(args.seeds)
    write_rates = _parse_float_list(args.write_rates)
    freshness_budgets = {
        "C0": 2000.0,
        "C1": 1000.0,
        "C2": float(args.c2_budget_ms),
        "C3": 0.0,
    }

    # Verify connectivity and server version up front
    probe = MilvusRAGStore(uri=args.uri, collection_name="rag_probe_tmp", dim=32)
    server_version = probe.server_version()
    probe.close()

    if args.embedder == "minilm":
        print("Loading sentence-transformers/all-MiniLM-L6-v2 ...", flush=True)
        embedder: EmbeddingProvider = SentenceTransformerEmbedder(
            "sentence-transformers/all-MiniLM-L6-v2"
        )
        corpus, queries_by_cluster = build_english_corpus()
    else:
        embedder = DeterministicEmbedder(dim=32)
        corpus, queries_by_cluster = build_synthetic_corpus()

    print(
        f"Precomputing base + revision embeddings ({len(corpus)} docs, dim={embedder.dim}) ...",
        flush=True,
    )
    t_pre = time.perf_counter()
    base_vectors, revision_pool = precompute_corpus_vectors(
        corpus=corpus, embedder=embedder, revision_slots=8
    )
    print(f"Precomputation finished in {time.perf_counter() - t_pre:.2f}s.\n", flush=True)

    print(
        f"Running LIVE Milvus {server_version} benchmark (PyMilvus {pymilvus.__version__}) | "
        f"embedder={embedder.model_name} (dim={embedder.dim}) | "
        f"queries/seed={args.queries} | seeds={seeds} | write_rates={write_rates} | "
        f"B_C2={args.c2_budget_ms:.0f}ms | L_SLO={args.latency_slo_ms:.0f}ms | "
        f"min_pulls={args.min_pulls_per_arm}\n"
    )

    all_records: list[LiveBenchmarkRecord] = []
    run_summaries: list[dict[str, Any]] = []
    by_class_rows: list[dict[str, Any]] = []

    for wr in write_rates:
        for seed in seeds:
            schedule = build_query_schedule(
                corpus=corpus,
                queries_by_cluster=queries_by_cluster,
                num_queries=args.queries,
                seed=seed,
            )
            print(f"[write_rate={wr:.1f}/s | seed={seed}]", flush=True)
            for policy_name in BENCHMARK_POLICIES:
                print(f"  -> {policy_name} ...", flush=True)
                recs, summ = run_policy_live(
                    policy_name=policy_name,
                    uri=args.uri,
                    embedder=embedder,
                    corpus=corpus,
                    base_vectors=base_vectors,
                    revision_pool=revision_pool,
                    schedule=schedule,
                    freshness_budgets_ms=freshness_budgets,
                    latency_slo_ms=args.latency_slo_ms,
                    write_rate_per_sec=wr,
                    alpha=args.alpha,
                    min_pulls_per_arm=args.min_pulls_per_arm,
                    seed=seed,
                )
                all_records.extend(recs)
                run_summaries.append(summ)

                for cls in CLASSES:
                    cls_recs = [r for r in recs if r.semantic_class == cls]
                    if cls_recs:
                        by_class_rows.append(
                            summarize_live_records(
                                cls_recs, extra={"semantic_class": cls}
                            )
                        )

    agg_rows = aggregate_live_runs(run_summaries)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(
        args.output_dir / "milvus_live_details.csv", [asdict(r) for r in all_records]
    )
    write_csv(args.output_dir / "milvus_live_runs.csv", run_summaries)
    write_csv(args.output_dir / "milvus_live_aggregated.csv", agg_rows)
    write_csv(args.output_dir / "milvus_live_by_class.csv", by_class_rows)

    metadata = {
        "benchmark_type": "empirical_live_milvus_phase2b",
        "writer_isolation": "multiprocessing.Process (spawn)",
        "milvus_server_version": server_version,
        "pymilvus_version": pymilvus.__version__,
        "python_version": platform.python_version(),
        "os": platform.platform(),
        "uri": args.uri,
        "embedder_model": embedder.model_name,
        "embedding_dim": embedder.dim,
        "corpus_size_docs": len(corpus),
        "queries_per_seed": args.queries,
        "seeds": seeds,
        "write_rates_per_sec": write_rates,
        "freshness_budgets_ms": freshness_budgets,
        "latency_slo_ms": args.latency_slo_ms,
        "alpha": args.alpha,
        "min_pulls_per_arm": args.min_pulls_per_arm,
        "server_user_yaml_graceful_time_ms": 500,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (args.output_dir / "milvus_live_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    for wr in write_rates:
        print(f"\n=== LIVE MILVUS 3.0.7 MULTI-SEED SUMMARY (write_rate={wr:.1f}/s) ===")
        header = (
            f"{'Policy':<29} | {'RetMs (mean±std)':>16} | {'P95Ms':>6} | "
            f"{'Rec@5':>5} | {'Q_sim':>5} | {'SecBr':>5} | {'IntBr':>5} | "
            f"{'Abort':>5} | {'Reward (mean±std)':>17}"
        )
        print(header)
        print("-" * len(header))
        wr_rows = [r for r in agg_rows if float(r["write_rate_per_sec"]) == wr]
        for row in wr_rows:
            ret_str = f"{row['avg_retrieval_ms_mean']:.2f}±{row['avg_retrieval_ms_std']:.2f}"
            rew_str = f"{row['avg_reward_mean']:.4f}±{row['avg_reward_std']:.4f}"
            print(
                f"{row['policy']:<29} | "
                f"{ret_str:>16} | "
                f"{row['p95_retrieval_ms_mean']:>6.2f} | "
                f"{row['avg_recall_at_k_mean']:>5.3f} | "
                f"{row['avg_rag_quality_sim_mean']:>5.3f} | "
                f"{row['security_breaches_total']:>5d} | "
                f"{row['integrity_breaches_total']:>5d} | "
                f"{row['aborts_total']:>5d} | "
                f"{rew_str:>17}"
            )
        hybrid_row = next(r for r in wr_rows if r["policy"] == "HybridRuleLinUCB")
        print(
            f"  HybridRuleLinUCB Total Arm Selections (wr={wr:.1f}/s): "
            f"Strong={hybrid_row['pulls_strong_total']}, "
            f"Bounded={hybrid_row['pulls_bounded_total']}, "
            f"Session={hybrid_row['pulls_session_total']}, "
            f"Eventually={hybrid_row['pulls_eventually_total']} | "
            f"AvgQueryEmbed={hybrid_row['avg_embedding_ms_mean']:.2f}ms"
        )

    print(f"\nResults saved under: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()