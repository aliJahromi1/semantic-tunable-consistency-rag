"""Minimal live connectivity and 4-consistency-level smoke test for Milvus 3.0.7."""
from __future__ import annotations

import hashlib
import time
from pymilvus import DataType, MilvusClient

COLLECTION_NAME = "rag_consistency_smoke_test"
VECTOR_DIM = 8
CONSISTENCY_LEVELS = ("Strong", "Bounded", "Session", "Eventually")


def make_embedding_hash(text: str, version: int, model_name: str = "deterministic-v1") -> str:
    payload = f"{model_name}|v{version}|{text}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def main() -> None:
    client = MilvusClient(uri="http://127.0.0.1:19530")
    try:
        server_ver = client.get_server_version()
        print(f"Connected to Milvus Server: {server_ver}")

        if client.has_collection(COLLECTION_NAME):
            client.drop_collection(COLLECTION_NAME)

        schema = MilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("chunk_pk", DataType.VARCHAR, is_primary=True, max_length=128)
        schema.add_field("doc_id", DataType.VARCHAR, max_length=64)
        schema.add_field("chunk_id", DataType.VARCHAR, max_length=64)
        schema.add_field("version", DataType.INT64)
        schema.add_field("semantic_class", DataType.VARCHAR, max_length=8)
        schema.add_field("is_published", DataType.BOOL)
        schema.add_field("is_deleted", DataType.BOOL)
        schema.add_field("embedding_hash", DataType.VARCHAR, max_length=64)
        schema.add_field("published_ts_ms", DataType.INT64)
        schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=VECTOR_DIM)

        index_params = client.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": 16, "efConstruction": 128},
        )

        client.create_collection(
            collection_name=COLLECTION_NAME,
            schema=schema,
            index_params=index_params,
        )
        client.load_collection(COLLECTION_NAME)

        now_ms = int(time.time() * 1000)
        sample_rows = [
            {
                "chunk_pk": f"doc_{i}::v1::c0",
                "doc_id": f"doc_{i}",
                "chunk_id": f"doc_{i}_c0",
                "version": 1,
                "semantic_class": f"C{i % 4}",
                "is_published": True,
                "is_deleted": False,
                "embedding_hash": make_embedding_hash(f"sample chunk {i}", 1),
                "published_ts_ms": now_ms,
                "embedding": [1.0 if j == (i % VECTOR_DIM) else 0.05 for j in range(VECTOR_DIM)],
            }
            for i in range(8)
        ]
        client.upsert(collection_name=COLLECTION_NAME, data=sample_rows)

        query_vec = [1.0, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05, 0.05]
        print("\nTesting per-query consistency_level on live Milvus:")
        for level in CONSISTENCY_LEVELS:
            t0 = time.perf_counter()
            res = client.search(
                collection_name=COLLECTION_NAME,
                data=[query_vec],
                limit=3,
                output_fields=[
                    "doc_id",
                    "chunk_id",
                    "version",
                    "semantic_class",
                    "is_published",
                    "is_deleted",
                    "embedding_hash",
                    "published_ts_ms",
                ],
                consistency_level=level,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            hits = res[0] if res else []
            top_doc = hits[0]["entity"]["doc_id"] if hits else "NONE"
            print(f"  {level:<10} | latency={elapsed_ms:>7.2f} ms | hits={len(hits)} | top_doc={top_doc}")

        client.drop_collection(COLLECTION_NAME)
        print("\nSmoke test passed and temporary collection cleaned up.")
    finally:
        client.close()


if __name__ == "__main__":
    main()