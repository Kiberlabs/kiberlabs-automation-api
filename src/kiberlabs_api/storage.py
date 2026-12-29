"""Concurrent SQLite WAL + FTS5 storage backing API audit logs, webhook idempotency, and RAG search."""

from __future__ import annotations

import random
import sqlite3
import threading
import time
import weakref
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

_SQLITE_OPEN_MAX_ATTEMPTS = 6


def _is_transient_sqlite_error(exc: sqlite3.OperationalError) -> bool:
    msg = str(exc).lower()
    return "locked" in msg or "busy" in msg

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS api_audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    method TEXT NOT NULL,
    path TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    latency_ms REAL NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS webhook_events (
    channel TEXT NOT NULL,
    message_id TEXT NOT NULL,
    sender_id TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (channel, message_id)
);

CREATE TABLE IF NOT EXISTS rag_chunks (
    chunk_id TEXT PRIMARY KEY,
    doc_id TEXT NOT NULL,
    title TEXT NOT NULL,
    section_ref TEXT NOT NULL,
    text TEXT NOT NULL,
    chunk_hash TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc ON rag_chunks (doc_id);

CREATE VIRTUAL TABLE IF NOT EXISTS rag_chunks_fts USING fts5(
    chunk_id UNINDEXED,
    title,
    section_ref,
    text,
    tokenize='unicode61 remove_diacritics 2'
);
"""


class _ConnHolder:
    """Thread-local wrapper whose collection closes the underlying SQLite connection on thread exit."""

    __slots__ = ("conn", "__weakref__")

    def __init__(self, conn: sqlite3.Connection) -> None:
        self.conn = conn


def _close_single_conn(
    conn: sqlite3.Connection,
    conns: set[sqlite3.Connection],
    lock: threading.RLock,
) -> None:
    """Close and untrack one SQLite connection when its owning worker thread exits."""
    with lock:
        if conn not in conns:
            return
        conns.discard(conn)
        try:
            conn.close()
        except sqlite3.Error:
            pass


def _close_tracked_conns(conns: set[sqlite3.Connection], lock: threading.RLock) -> None:
    """Close all tracked SQLite connections cleanly (used by weakref.finalize)."""
    with lock:
        to_close = list(conns)
        conns.clear()
    for conn in to_close:
        try:
            conn.close()
        except sqlite3.Error:
            pass


class GatewayStore:
    """Thread-safe SQLite WAL + FTS5 persistence layer shared by all gateway endpoints."""

    def __init__(self, db_path: str | Path) -> None:
        """Initialize SQLite in WAL mode (busy_timeout=5000ms) and bootstrap schema tables."""
        self.db_path = Path(db_path)
        self._is_memory = str(self.db_path) == ":memory:"
        if not self._is_memory:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self._conns_lock = threading.RLock()
        self._conns_cond = threading.Condition(self._conns_lock)
        self._memory_lock = threading.RLock()
        self._memory_conn: sqlite3.Connection | None = None
        self._conns: set[sqlite3.Connection] = set()
        self._active_borrows = 0
        self._closed = False
        self._finalizer = weakref.finalize(self, _close_tracked_conns, self._conns, self._conns_lock)

        conn = self._open_connection(init_schema=True)
        with self._conns_lock:
            self._conns.add(conn)
            if self._is_memory:
                self._memory_conn = conn
            else:
                self._bind_thread_conn(conn)

    def _open_connection(self, init_schema: bool = False) -> sqlite3.Connection:
        """Open a SQLite connection configured for concurrent WAL readers/writers."""
        for attempt in range(_SQLITE_OPEN_MAX_ATTEMPTS):
            conn: sqlite3.Connection | None = None
            try:
                conn = sqlite3.connect(str(self.db_path), timeout=5.0, check_same_thread=False)
                conn.execute("PRAGMA busy_timeout=5000;")
                mode_row = conn.execute("PRAGMA journal_mode;").fetchone()
                mode = str(mode_row[0]).lower() if mode_row else ""
                if mode not in ("wal", "memory"):
                    conn.execute("PRAGMA journal_mode=WAL;")
                conn.execute("PRAGMA synchronous=NORMAL;")
                conn.execute("PRAGMA foreign_keys=ON;")
                if init_schema:
                    with conn:
                        conn.executescript(SCHEMA_SQL)
                return conn
            except sqlite3.OperationalError as exc:
                if conn is not None:
                    try:
                        conn.close()
                    except sqlite3.Error:
                        pass
                if _is_transient_sqlite_error(exc) and attempt < _SQLITE_OPEN_MAX_ATTEMPTS - 1:
                    time.sleep(min(0.2, 0.02 * (2 ** attempt)) + random.uniform(0.0, 0.02))
                    continue
                raise
            except BaseException:
                if conn is not None:
                    try:
                        conn.close()
                    except sqlite3.Error:
                        pass
                raise
        raise sqlite3.OperationalError("database is locked")

    def _bind_thread_conn(self, conn: sqlite3.Connection) -> None:
        """Bind a disk connection to the current thread with automatic close on thread exit."""
        holder = _ConnHolder(conn)
        weakref.finalize(holder, _close_single_conn, conn, self._conns, self._conns_lock)
        self._local.holder = holder

    def _acquire_disk_conn(self, *, borrow: bool) -> sqlite3.Connection:
        with self._conns_lock:
            if self._closed:
                raise sqlite3.ProgrammingError("Cannot operate on a closed GatewayStore.")
            holder = getattr(self._local, "holder", None)
            if holder is not None and holder.conn in self._conns:
                if borrow:
                    self._active_borrows += 1
                return holder.conn
        new_conn = self._open_connection()
        with self._conns_lock:
            if self._closed:
                closed = True
            else:
                self._conns.add(new_conn)
                self._bind_thread_conn(new_conn)
                if borrow:
                    self._active_borrows += 1
                closed = False
        if closed:
            try:
                new_conn.close()
            except sqlite3.Error:
                pass
            raise sqlite3.ProgrammingError("Cannot operate on a closed GatewayStore.")
        return new_conn

    def _conn(self) -> sqlite3.Connection:
        """Return this thread's persistent WAL connection (or shared :memory: connection)."""
        if self._is_memory:
            with self._memory_lock:
                with self._conns_lock:
                    if self._closed or self._memory_conn is None:
                        raise sqlite3.ProgrammingError("Cannot operate on a closed GatewayStore.")
                    return self._memory_conn
        return self._acquire_disk_conn(borrow=False)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Yield this thread's persistent WAL connection (or locked shared :memory: connection)."""
        if self._is_memory:
            self._memory_lock.acquire()
            try:
                conn = self._conn()
            except BaseException:
                self._memory_lock.release()
                raise
        else:
            conn = self._acquire_disk_conn(borrow=True)
        try:
            try:
                yield conn
                if conn.in_transaction:
                    conn.commit()
            except BaseException:
                try:
                    if conn.in_transaction:
                        conn.rollback()
                except sqlite3.Error:
                    pass
                raise
        finally:
            if self._is_memory:
                self._memory_lock.release()
            else:
                with self._conns_cond:
                    self._active_borrows -= 1
                    if self._closed and self._active_borrows == 0:
                        self._conns_cond.notify_all()

    def close(self) -> None:
        """Close all tracked thread-local SQLite connections cleanly after active borrows drain."""
        with self._memory_lock:
            with self._conns_cond:
                self._closed = True
                self._memory_conn = None
                while self._active_borrows > 0:
                    self._conns_cond.wait()
                to_close = list(self._conns)
                self._conns.clear()
            self._local = threading.local()
            for conn in to_close:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            self._finalizer.detach()

    def __enter__(self) -> GatewayStore:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def journal_mode(self) -> str:
        """Return active SQLite journal mode (expected: 'wal')."""
        with self._connect() as conn:
            row = conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def log_request(
        self,
        request_id: str,
        method: str,
        path: str,
        status_code: int,
        latency_ms: float,
    ) -> None:
        """Persist one HTTP request telemetry row to api_audit_log."""
        now_iso = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO api_audit_log (request_id, method, path, status_code, latency_ms, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (request_id, method, path, status_code, round(latency_ms, 2), now_iso),
            )

    def recent_audit(self, limit: int = 20) -> list[dict[str, object]]:
        """Return the latest API audit log records ordered newest-first."""
        bounded = max(1, min(int(limit), 100))
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT request_id, method, path, status_code, latency_ms, created_at "
                "FROM api_audit_log ORDER BY id DESC LIMIT ?",
                (bounded,),
            ).fetchall()
            return [
                {"request_id": r[0], "method": r[1], "path": r[2], "status_code": r[3], "latency_ms": r[4], "created_at": r[5]}
                for r in rows
            ]

    def record_webhook_once(
        self,
        channel: str,
        message_id: str,
        sender_id: str,
        status: str,
    ) -> bool:
        """Atomically insert (channel, message_id) into webhook_events.

        Returns True on first delivery, or False if the webhook is a duplicate retry.
        """
        now_iso = datetime.now(timezone.utc).isoformat()
        try:
            with self._connect() as conn:
                conn.execute(
                    "INSERT INTO webhook_events (channel, message_id, sender_id, status, created_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (channel, message_id, sender_id, status, now_iso),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def upsert_rag_chunks(self, doc_id: str, rows: list[tuple[str, str, str, str, str]]) -> int:
        """Atomically replace all indexed chunks for doc_id across both rag_chunks and FTS5."""
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                "DELETE FROM rag_chunks_fts WHERE chunk_id IN (SELECT chunk_id FROM rag_chunks WHERE doc_id = ?)",
                (doc_id,),
            )
            conn.execute("DELETE FROM rag_chunks WHERE doc_id = ?", (doc_id,))

            conn.executemany(
                "INSERT INTO rag_chunks (chunk_id, doc_id, title, section_ref, text, chunk_hash) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                ((cid, doc_id, title, sec, txt, chash) for cid, title, sec, txt, chash in rows),
            )
            conn.executemany(
                "INSERT INTO rag_chunks_fts (chunk_id, title, section_ref, text) VALUES (?, ?, ?, ?)",
                ((cid, title, sec, txt) for cid, title, sec, txt, _ in rows),
            )
        return len(rows)

    def search_rag_fts(self, fts_expr: str, top_k: int = 3) -> list[dict[str, object]]:
        """Execute a BM25-ranked FTS5 query and return up to top_k grounded chunks."""
        if not fts_expr or not fts_expr.strip():
            return []
        bounded_k = max(1, min(int(top_k), 250))
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT
                    c.chunk_id, c.doc_id, c.title, c.section_ref, c.text, c.chunk_hash,
                    bm25(rag_chunks_fts, 0.0, 1.0, 2.0, 1.0) AS raw_bm25
                FROM rag_chunks_fts
                JOIN rag_chunks c ON c.chunk_id = rag_chunks_fts.chunk_id
                WHERE rag_chunks_fts MATCH ?
                ORDER BY raw_bm25 ASC
                LIMIT ?
                """,
                (fts_expr, bounded_k),
            ).fetchall()
            return [
                {"chunk_id": r[0], "doc_id": r[1], "title": r[2], "section_ref": r[3], "text": r[4], "chunk_hash": r[5], "raw_bm25": r[6]}
                for r in rows
            ]
