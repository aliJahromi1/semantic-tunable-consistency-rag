"""Thread- and process-safe SQLite Authoritative Registry for Document, Version, and ACL state.

Serves as the ground-truth source of truth independent of Milvus visibility lag,
enabling mandatory post-retrieval authorization, version, and hash validation.
"""
from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class AuthoritativeDocument:
    doc_id: str
    semantic_class: str
    current_version: int
    is_published: bool
    is_deleted: bool
    expected_embedding_hash: str
    updated_ts_ms: int


class AuthoritativeRegistry:
    """Authoritative metadata & ACL store backed by SQLite (WAL mode)."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            self._db_path,
            timeout=30.0,
            check_same_thread=False,
        )
        self._conn.row_factory = sqlite3.Row
        try:
            with self._lock:
                self._conn.execute("PRAGMA busy_timeout=10000;")
                if self._db_path != ":memory:":
                    self._conn.execute("PRAGMA journal_mode=WAL;")
                self._conn.execute("PRAGMA synchronous=NORMAL;")
                self._create_tables()
        except Exception:
            self._conn.close()
            raise

    def _create_tables(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                semantic_class TEXT NOT NULL,
                current_version INTEGER NOT NULL,
                is_published INTEGER NOT NULL,
                is_deleted INTEGER NOT NULL,
                expected_embedding_hash TEXT NOT NULL,
                updated_ts_ms INTEGER NOT NULL
            );

            CREATE TABLE IF NOT EXISTS acl (
                doc_id TEXT NOT NULL,
                user_id TEXT NOT NULL,
                authorized INTEGER NOT NULL,
                updated_ts_ms INTEGER NOT NULL,
                PRIMARY KEY (doc_id, user_id)
            );

            CREATE TABLE IF NOT EXISTS version_counters (
                doc_id TEXT PRIMARY KEY,
                last_allocated_version INTEGER NOT NULL
            );
            """
        )
        self._conn.commit()

    def allocate_next_version(self, doc_id: str, start_version: int = 1) -> int:
        """Atomically allocate the next monotonic version across processes."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                row = self._conn.execute(
                    "SELECT last_allocated_version FROM version_counters WHERE doc_id = ?",
                    (doc_id,),
                ).fetchone()
                if row is None:
                    next_ver = int(start_version) + 1
                    self._conn.execute(
                        "INSERT INTO version_counters (doc_id, last_allocated_version) VALUES (?, ?)",
                        (doc_id, next_ver),
                    )
                else:
                    next_ver = int(row["last_allocated_version"]) + 1
                    self._conn.execute(
                        "UPDATE version_counters SET last_allocated_version = ? WHERE doc_id = ?",
                        (next_ver, doc_id),
                    )
                self._conn.commit()
                return next_ver
            except Exception:
                self._conn.rollback()
                raise

    def upsert_document(
        self,
        doc_id: str,
        semantic_class: str,
        current_version: int,
        expected_embedding_hash: str,
        is_published: bool = True,
        is_deleted: bool = False,
        updated_ts_ms: int | None = None,
    ) -> AuthoritativeDocument:
        ts_ms = int(time.time() * 1000) if updated_ts_ms is None else int(updated_ts_ms)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO documents (
                    doc_id, semantic_class, current_version,
                    is_published, is_deleted, expected_embedding_hash, updated_ts_ms
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                    semantic_class = excluded.semantic_class,
                    current_version = excluded.current_version,
                    is_published = excluded.is_published,
                    is_deleted = excluded.is_deleted,
                    expected_embedding_hash = excluded.expected_embedding_hash,
                    updated_ts_ms = excluded.updated_ts_ms
                """,
                (
                    doc_id,
                    semantic_class,
                    int(current_version),
                    int(bool(is_published)),
                    int(bool(is_deleted)),
                    expected_embedding_hash,
                    ts_ms,
                ),
            )
            self._conn.commit()
        return AuthoritativeDocument(
            doc_id=doc_id,
            semantic_class=semantic_class,
            current_version=int(current_version),
            is_published=bool(is_published),
            is_deleted=bool(is_deleted),
            expected_embedding_hash=expected_embedding_hash,
            updated_ts_ms=ts_ms,
        )

    def mark_deleted(self, doc_id: str, updated_ts_ms: int | None = None) -> None:
        ts_ms = int(time.time() * 1000) if updated_ts_ms is None else int(updated_ts_ms)
        with self._lock:
            self._conn.execute(
                """
                UPDATE documents
                SET is_deleted = 1, updated_ts_ms = ?
                WHERE doc_id = ?
                """,
                (ts_ms, doc_id),
            )
            self._conn.commit()

    def set_acl(
        self,
        doc_id: str,
        user_id: str,
        authorized: bool,
        updated_ts_ms: int | None = None,
    ) -> None:
        ts_ms = int(time.time() * 1000) if updated_ts_ms is None else int(updated_ts_ms)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO acl (doc_id, user_id, authorized, updated_ts_ms)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(doc_id, user_id) DO UPDATE SET
                    authorized = excluded.authorized,
                    updated_ts_ms = excluded.updated_ts_ms
                """,
                (doc_id, user_id, int(bool(authorized)), ts_ms),
            )
            self._conn.commit()

    def is_authorized(
        self,
        doc_id: str,
        user_id: str,
        default_allow_public: bool = True,
    ) -> bool:
        """Return authoritative authorization decision.

        For C3 (security-sensitive) documents, deny-by-default unless an explicit
        authorized=1 ACL entry exists for (doc_id, user_id).
        """
        with self._lock:
            doc = self.get_document(doc_id)
            if doc is None or doc.is_deleted or not doc.is_published:
                return False

            row = self._conn.execute(
                "SELECT authorized FROM acl WHERE doc_id = ? AND user_id = ?",
                (doc_id, user_id),
            ).fetchone()
            if row is not None:
                return bool(row["authorized"])

            if doc.semantic_class == "C3":
                return False
            return default_allow_public

    def get_document(self, doc_id: str) -> AuthoritativeDocument | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM documents WHERE doc_id = ?",
                (doc_id,),
            ).fetchone()
            if row is None:
                return None
            return AuthoritativeDocument(
                doc_id=str(row["doc_id"]),
                semantic_class=str(row["semantic_class"]),
                current_version=int(row["current_version"]),
                is_published=bool(row["is_published"]),
                is_deleted=bool(row["is_deleted"]),
                expected_embedding_hash=str(row["expected_embedding_hash"]),
                updated_ts_ms=int(row["updated_ts_ms"]),
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()