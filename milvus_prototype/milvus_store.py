"""Milvus 3.0.7 vector store adapter and pluggable EmbeddingProvider implementations.

Supports both lightweight DeterministicEmbedder (Phase 2-A) and dense neural
SentenceTransformerEmbedder (Phase 2-B, e.g., all-MiniLM-L6-v2) behind a unified
EmbeddingProvider interface.
"""
from __future__ import annotations

import hashlib
import math
import re
import time
from dataclasses import dataclass
from typing import Protocol, Sequence

from pymilvus import DataType, MilvusClient

VALID_CONSISTENCY_LEVELS: tuple[str, ...] = (
    "Strong",
    "Bounded",
    "Session",
    "Eventually",
)


class EmbeddingProvider(Protocol):
    model_name: str
    dim: int

    def embed(self, text: str) -> list[float]:
        ...

    def embed_batch(self, texts: Sequence[str], batch_size: int = 64) -> list[list[float]]:
        ...


class DeterministicEmbedder:
    """Lightweight hashed-token embedder producing L2-normalized vectors."""

    def __init__(self, dim: int = 32, model_name: str = "deterministic-hash-v1") -> None:
        if dim <= 0:
            raise ValueError("dim must be positive")
        self.dim = dim
        self.model_name = model_name

    def embed(self, text: str) -> list[float]:
        vec = [0.0] * self.dim
        tokens = re.findall(r"[a-zA-Z0-9_]+", text.lower())
        if not tokens:
            tokens = ["__empty__"]
        for tok in tokens:
            digest = hashlib.sha256(tok.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[idx] += sign

        norm = math.sqrt(sum(v * v for v in vec))
        if norm == 0.0:
            vec[0] = 1.0
            return vec
        return [v / norm for v in vec]

    def embed_batch(self, texts: Sequence[str], batch_size: int = 64) -> list[list[float]]:
        return [self.embed(t) for t in texts]


class SentenceTransformerEmbedder:
    """Dense neural embedder backed by SentenceTransformers (e.g., all-MiniLM-L6-v2)."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self._model = SentenceTransformer(model_name, device=device)
        dim_fn = getattr(
            self._model,
            "get_embedding_dimension",
            self._model.get_sentence_embedding_dimension,
        )
        dim = dim_fn()
        if dim is None:
            raise RuntimeError(f"Could not determine embedding dimension for {model_name}")
        self.dim = int(dim)

    def embed(self, text: str) -> list[float]:
        vec = self._model.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [float(x) for x in vec.tolist()]

    def embed_batch(self, texts: Sequence[str], batch_size: int = 64) -> list[list[float]]:
        if not texts:
            return []
        vecs = self._model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in row] for row in vecs.tolist()]


def make_embedding_hash(text: str, version: int, model_name: str) -> str:
    payload = f"{model_name}|v{version}|{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass(frozen=True)
class MilvusChunk:
    doc_id: str
    chunk_id: str
    version: int
    semantic_class: str
    content_text: str
    embedding_hash: str
    embedding: Sequence[float]
    is_published: bool = True
    is_deleted: bool = False
    published_ts_ms: int | None = None

    @property
    def chunk_pk(self) -> str:
        return f"{self.doc_id}::{self.chunk_id}"


@dataclass(frozen=True)
class MilvusHit:
    chunk_pk: str
    doc_id: str
    chunk_id: str
    version: int
    semantic_class: str
    content_text: str
    is_published: bool
    is_deleted: bool
    embedding_hash: str
    published_ts_ms: int
    score: float


class MilvusRAGStore:
    """Thin wrapper around PyMilvus 3.0.4 MilvusClient supporting per-query consistency."""

    OUTPUT_FIELDS: tuple[str, ...] = (
        "chunk_pk",
        "doc_id",
        "chunk_id",
        "version",
        "semantic_class",
        "content_text",
        "is_published",
        "is_deleted",
        "embedding_hash",
        "published_ts_ms",
    )

    def __init__(
        self,
        uri: str = "http://127.0.0.1:19530",
        collection_name: str = "rag_semantic_chunks",
        dim: int = 32,
    ) -> None:
        self.uri = uri
        self.collection_name = collection_name
        self.dim = dim
        self.client = MilvusClient(uri=uri)

    def server_version(self) -> str:
        return str(self.client.get_server_version())

    def ensure_collection(self, recreate: bool = False) -> None:
        exists = self.client.has_collection(self.collection_name)
        if exists and recreate:
            self.client.drop_collection(self.collection_name)
            exists = False

        if not exists:
            schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field("chunk_pk", DataType.VARCHAR, is_primary=True, max_length=128)
            schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
            schema.add_field("chunk_id", DataType.VARCHAR, max_length=64)
            schema.add_field("version", DataType.INT64)
            schema.add_field("semantic_class", DataType.VARCHAR, max_length=8)
            schema.add_field("content_text", DataType.VARCHAR, max_length=2048)
            schema.add_field("is_published", DataType.BOOL)
            schema.add_field("is_deleted", DataType.BOOL)
            schema.add_field("embedding_hash", DataType.VARCHAR, max_length=64)
            schema.add_field("published_ts_ms", DataType.INT64)
            schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.dim)

            index_params = self.client.prepare_index_params()
            index_params.add_index(
                field_name="embedding",
                index_type="HNSW",
                metric_type="COSINE",
                params={"M": 16, "efConstruction": 128},
            )
            self.client.create_collection(
                collection_name=self.collection_name,
                schema=schema,
                index_params=index_params,
            )

        self.client.load_collection(self.collection_name)

    def upsert_chunks(self, chunks: Sequence[MilvusChunk]) -> None:
        if not chunks:
            return
        now_ms = int(time.time() * 1000)
        rows = [
            {
                "chunk_pk": c.chunk_pk,
                "doc_id": c.doc_id,
                "chunk_id": c.chunk_id,
                "version": int(c.version),
                "semantic_class": c.semantic_class,
                "content_text": c.content_text,
                "is_published": bool(c.is_published),
                "is_deleted": bool(c.is_deleted),
                "embedding_hash": c.embedding_hash,
                "published_ts_ms": now_ms if c.published_ts_ms is None else int(c.published_ts_ms),
                "embedding": list(c.embedding),
            }
            for c in chunks
        ]
        self.client.upsert(collection_name=self.collection_name, data=rows)

    def delete_by_doc_id(self, doc_id: str) -> None:
        escaped = doc_id.replace('"', '\\"')
        self.client.delete(
            collection_name=self.collection_name,
            filter=f'doc_id == "{escaped}"',
        )

    def flush(self) -> None:
        self.client.flush(collection_name=self.collection_name)

    def search(
        self,
        query_vector: Sequence[float],
        top_k: int = 5,
        consistency_level: str = "Bounded",
        filter_expr: str | None = None,
    ) -> tuple[list[MilvusHit], float]:
        if consistency_level not in VALID_CONSISTENCY_LEVELS:
            raise ValueError(f"Unsupported consistency_level: {consistency_level}")

        search_kwargs: dict[str, object] = {
            "collection_name": self.collection_name,
            "data": [list(query_vector)],
            "limit": int(top_k),
            "output_fields": list(self.OUTPUT_FIELDS),
            "consistency_level": consistency_level,
        }
        if filter_expr:
            search_kwargs["filter"] = filter_expr

        t0 = time.perf_counter()
        raw_res = self.client.search(**search_kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        hits: list[MilvusHit] = []
        raw_hits = raw_res[0] if raw_res else []
        for item in raw_hits:
            entity = item["entity"]
            hits.append(
                MilvusHit(
                    chunk_pk=str(entity["chunk_pk"]),
                    doc_id=str(entity["doc_id"]),
                    chunk_id=str(entity["chunk_id"]),
                    version=int(entity["version"]),
                    semantic_class=str(entity["semantic_class"]),
                    content_text=str(entity["content_text"]),
                    is_published=bool(entity["is_published"]),
                    is_deleted=bool(entity["is_deleted"]),
                    embedding_hash=str(entity["embedding_hash"]),
                    published_ts_ms=int(entity["published_ts_ms"]),
                    score=float(item.get("distance", 0.0)),
                )
            )
        return hits, latency_ms

    def drop_collection(self) -> None:
        if self.client.has_collection(self.collection_name):
            self.client.drop_collection(self.collection_name)

    def close(self) -> None:
        self.client.close()