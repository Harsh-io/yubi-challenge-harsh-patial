"""SQLite storage backend with WAL mode, revision history, and hash-chained audit log."""

import hashlib
import json
import sqlite3
import threading
from collections.abc import Iterable
from datetime import datetime
from pathlib import Path

from voice_guard.checks.base import AttemptRecord
from voice_guard.domain.models import RejectedRecord
from voice_guard.domain.verdict import AuditResult
from voice_guard.storage.interface import (
    AuditLogVerification,
    AuditLookupKey,
    StoredAuditRecord,
)


def compute_audit_log_row_hash(
    *,
    seq: int,
    event_type: str,
    call_id: str | None,
    payload_json: str,
    recorded_at: str,
    prev_hash: str,
) -> str:
    """Compute SHA-256 hash linking an audit_log row to its predecessor."""
    canonical = f"{seq}|{event_type}|{call_id or ''}|{payload_json}|{recorded_at}|{prev_hash}"
    return f"sha256:{hashlib.sha256(canonical.encode('utf-8')).hexdigest()}"


class SQLiteAuditStorage:
    """SQLite implementation of AuditStorage using WAL mode and atomic hash chaining."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        synchronous: str = "FULL",
        commit_interval: int = 1,
    ) -> None:
        if synchronous not in {"FULL", "NORMAL"}:
            raise ValueError("synchronous must be 'FULL' or 'NORMAL'.")
        if commit_interval < 1:
            raise ValueError("commit_interval must be >= 1.")
        self._synchronous = synchronous
        self._commit_interval = commit_interval
        self._pending_writes = 0
        self._db_path = Path(db_path)
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _flush_locked(self) -> None:
        if self._conn.in_transaction:
            self._conn.commit()
        self._pending_writes = 0

    def _init_schema(self) -> None:
        with self._lock:
            self._flush_locked()
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute(f"PRAGMA synchronous={self._synchronous};")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS audit_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_id TEXT NOT NULL,
                    input_hash TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    policy_hash TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    is_retryable INTEGER NOT NULL,
                    revision INTEGER NOT NULL DEFAULT 1,
                    result_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE(call_id, input_hash, policy_version, model, prompt_version)
                );

                CREATE TABLE IF NOT EXISTS audit_result_history (
                    history_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_id TEXT NOT NULL,
                    input_hash TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    model TEXT NOT NULL,
                    prompt_version TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    verdict TEXT NOT NULL,
                    is_retryable INTEGER NOT NULL,
                    superseded INTEGER NOT NULL DEFAULT 0,
                    result_json TEXT NOT NULL,
                    recorded_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS call_attempts (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    call_id TEXT NOT NULL,
                    borrower_ref TEXT NOT NULL,
                    started_at TEXT NOT NULL,
                    input_hash TEXT NOT NULL DEFAULT '',
                    UNIQUE(call_id, started_at, input_hash)
                );
                CREATE INDEX IF NOT EXISTS idx_call_attempts_borrower
                    ON call_attempts(borrower_ref);

                CREATE TABLE IF NOT EXISTS rejected_records (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    batch_id TEXT NOT NULL,
                    raw_index INTEGER NOT NULL,
                    call_id TEXT,
                    reason TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    UNIQUE(batch_id, raw_index)
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    seq INTEGER PRIMARY KEY,
                    event_type TEXT NOT NULL,
                    call_id TEXT,
                    payload_json TEXT NOT NULL,
                    recorded_at TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    row_hash TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_log_checkpoint (
                    id INTEGER PRIMARY KEY CHECK (id = 1),
                    total_entries INTEGER NOT NULL,
                    head_hash TEXT NOT NULL
                );
                """
            )
            cur.execute("PRAGMA table_info(call_attempts)")
            attempt_cols = {str(row["name"]) for row in cur.fetchall()}
            if attempt_cols and "input_hash" not in attempt_cols:
                cur.executescript(
                    """
                    ALTER TABLE call_attempts RENAME TO _call_attempts_legacy;
                    CREATE TABLE call_attempts (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        call_id TEXT NOT NULL,
                        borrower_ref TEXT NOT NULL,
                        started_at TEXT NOT NULL,
                        input_hash TEXT NOT NULL DEFAULT '',
                        UNIQUE(call_id, started_at, input_hash)
                    );
                    INSERT OR IGNORE INTO call_attempts (
                        call_id, borrower_ref, started_at, input_hash
                    )
                    SELECT call_id, borrower_ref, started_at, ''
                    FROM _call_attempts_legacy;
                    DROP TABLE _call_attempts_legacy;
                    CREATE INDEX IF NOT EXISTS idx_call_attempts_borrower
                        ON call_attempts(borrower_ref);
                    """
                )
            self._conn.commit()

    def _append_log_in_tx(
        self,
        cur: sqlite3.Cursor,
        *,
        event_type: str,
        call_id: str | None,
        payload: dict[str, object],
        recorded_at: str,
    ) -> None:
        cur.execute("SELECT total_entries, head_hash FROM audit_log_checkpoint WHERE id = 1")
        row = cur.fetchone()
        if row is None:
            next_seq = 1
            prev_hash = "GENESIS"
        else:
            next_seq = int(row["total_entries"]) + 1
            prev_hash = str(row["head_hash"])

        payload_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        row_hash = compute_audit_log_row_hash(
            seq=next_seq,
            event_type=event_type,
            call_id=call_id,
            payload_json=payload_json,
            recorded_at=recorded_at,
            prev_hash=prev_hash,
        )
        cur.execute(
            """
            INSERT INTO audit_log (
                seq, event_type, call_id, payload_json, recorded_at, prev_hash, row_hash
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (next_seq, event_type, call_id, payload_json, recorded_at, prev_hash, row_hash),
        )
        cur.execute(
            """
            INSERT INTO audit_log_checkpoint (id, total_entries, head_hash)
            VALUES (1, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                total_entries = excluded.total_entries,
                head_hash = excluded.head_hash
            """,
            (next_seq, row_hash),
        )

    def get_audit(self, key: AuditLookupKey) -> StoredAuditRecord | None:
        with self._lock:
            self._flush_locked()
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT is_retryable, revision, result_json
                FROM audit_results
                WHERE call_id = ?
                  AND input_hash = ?
                  AND policy_version = ?
                  AND model = ?
                  AND prompt_version = ?
                """,
                (
                    key.call_id,
                    key.input_hash,
                    key.policy_version,
                    key.model,
                    key.prompt_version,
                ),
            )
            row = cur.fetchone()
            if row is None:
                return None
            return StoredAuditRecord(
                key=key,
                is_retryable=bool(row["is_retryable"]),
                revision=int(row["revision"]),
                result=AuditResult.model_validate_json(str(row["result_json"])),
            )

    def get_history(self, key: AuditLookupKey) -> tuple[StoredAuditRecord, ...]:
        with self._lock:
            self._flush_locked()
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT is_retryable, revision, result_json
                FROM audit_result_history
                WHERE call_id = ?
                  AND input_hash = ?
                  AND policy_version = ?
                  AND model = ?
                  AND prompt_version = ?
                ORDER BY revision ASC
                """,
                (
                    key.call_id,
                    key.input_hash,
                    key.policy_version,
                    key.model,
                    key.prompt_version,
                ),
            )
            rows = cur.fetchall()
            return tuple(
                StoredAuditRecord(
                    key=key,
                    is_retryable=bool(row["is_retryable"]),
                    revision=int(row["revision"]),
                    result=AuditResult.model_validate_json(str(row["result_json"])),
                )
                for row in rows
            )

    def save_audit(
        self,
        key: AuditLookupKey,
        result: AuditResult,
        *,
        is_retryable: bool,
        recorded_at: datetime,
    ) -> StoredAuditRecord:
        recorded_iso = recorded_at.isoformat()
        result_json = result.model_dump_json()

        with self._lock:
            cur = self._conn.cursor()
            if not self._conn.in_transaction:
                cur.execute("BEGIN IMMEDIATE")
            try:
                cur.execute(
                    """
                    SELECT id, is_retryable, revision, result_json
                    FROM audit_results
                    WHERE call_id = ?
                      AND input_hash = ?
                      AND policy_version = ?
                      AND model = ?
                      AND prompt_version = ?
                    """,
                    (
                        key.call_id,
                        key.input_hash,
                        key.policy_version,
                        key.model,
                        key.prompt_version,
                    ),
                )
                existing = cur.fetchone()

                if existing is not None:
                    existing_retryable = bool(existing["is_retryable"])
                    existing_rev = int(existing["revision"])
                    if not existing_retryable:
                        # Idempotent return: already have a complete result for this key.
                        self._flush_locked()
                        return StoredAuditRecord(
                            key=key,
                            is_retryable=False,
                            revision=existing_rev,
                            result=AuditResult.model_validate_json(str(existing["result_json"])),
                        )

                    new_revision = existing_rev + 1
                    cur.execute(
                        """
                        UPDATE audit_result_history
                        SET superseded = 1
                        WHERE call_id = ?
                          AND input_hash = ?
                          AND policy_version = ?
                          AND model = ?
                          AND prompt_version = ?
                          AND superseded = 0
                        """,
                        (
                            key.call_id,
                            key.input_hash,
                            key.policy_version,
                            key.model,
                            key.prompt_version,
                        ),
                    )
                    cur.execute(
                        """
                        UPDATE audit_results
                        SET policy_hash = ?,
                            verdict = ?,
                            is_retryable = ?,
                            revision = ?,
                            result_json = ?,
                            updated_at = ?
                        WHERE id = ?
                        """,
                        (
                            result.policy_hash,
                            result.verdict.value,
                            int(is_retryable),
                            new_revision,
                            result_json,
                            recorded_iso,
                            int(existing["id"]),
                        ),
                    )
                    event_type = "AUDIT_SUPERSEDED"
                else:
                    new_revision = 1
                    cur.execute(
                        """
                        INSERT INTO audit_results (
                            call_id, input_hash, policy_version, policy_hash,
                            model, prompt_version, verdict, is_retryable,
                            revision, result_json, created_at, updated_at
                        )
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            key.call_id,
                            key.input_hash,
                            key.policy_version,
                            result.policy_hash,
                            key.model,
                            key.prompt_version,
                            result.verdict.value,
                            int(is_retryable),
                            new_revision,
                            result_json,
                            recorded_iso,
                            recorded_iso,
                        ),
                    )
                    event_type = "AUDIT_RECORDED"

                cur.execute(
                    """
                    INSERT INTO audit_result_history (
                        call_id, input_hash, policy_version, model, prompt_version,
                        revision, verdict, is_retryable, superseded, result_json, recorded_at
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                    """,
                    (
                        key.call_id,
                        key.input_hash,
                        key.policy_version,
                        key.model,
                        key.prompt_version,
                        new_revision,
                        result.verdict.value,
                        int(is_retryable),
                        result_json,
                        recorded_iso,
                    ),
                )

                self._append_log_in_tx(
                    cur,
                    event_type=event_type,
                    call_id=key.call_id,
                    payload={
                        "input_hash": key.input_hash,
                        "policy_version": key.policy_version,
                        "model": key.model,
                        "prompt_version": key.prompt_version,
                        "revision": new_revision,
                        "verdict": result.verdict.value,
                        "is_retryable": is_retryable,
                    },
                    recorded_at=recorded_iso,
                )
                self._pending_writes += 1
                if self._pending_writes >= self._commit_interval:
                    self._flush_locked()
            except Exception:
                self._conn.rollback()
                self._pending_writes = 0
                raise

        return StoredAuditRecord(
            key=key,
            is_retryable=is_retryable,
            revision=new_revision,
            result=result,
        )

    def record_attempts(self, attempts: Iterable[AttemptRecord]) -> None:
        rows = [
            (item.call_id, item.borrower_ref, item.started_at.isoformat(), item.input_hash)
            for item in attempts
        ]
        if not rows:
            return
        with self._lock:
            self._flush_locked()
            cur = self._conn.cursor()
            cur.executemany(
                """
                INSERT OR IGNORE INTO call_attempts (
                    call_id, borrower_ref, started_at, input_hash
                )
                VALUES (?, ?, ?, ?)
                """,
                rows,
            )
            self._conn.commit()

    def list_attempts(self, borrower_refs: Iterable[str]) -> tuple[AttemptRecord, ...]:
        refs = tuple(dict.fromkeys(borrower_refs))
        if not refs:
            return ()
        results: list[AttemptRecord] = []
        with self._lock:
            self._flush_locked()
            cur = self._conn.cursor()
            for start in range(0, len(refs), 500):
                chunk = refs[start : start + 500]
                placeholders = ",".join("?" for _ in chunk)
                cur.execute(
                    f"""
                    SELECT call_id, borrower_ref, started_at, input_hash
                    FROM call_attempts
                    WHERE borrower_ref IN ({placeholders})
                    """,
                    chunk,
                )
                for row in cur.fetchall():
                    results.append(
                        AttemptRecord(
                            call_id=str(row["call_id"]),
                            borrower_ref=str(row["borrower_ref"]),
                            started_at=datetime.fromisoformat(str(row["started_at"])),
                            input_hash=str(row["input_hash"]),
                        )
                    )
        return tuple(results)

    def record_rejected(
        self,
        batch_id: str,
        rejected: RejectedRecord,
        *,
        recorded_at: datetime,
    ) -> None:
        raw_index = -1 if rejected.raw_index is None else rejected.raw_index
        recorded_iso = recorded_at.isoformat()
        with self._lock:
            cur = self._conn.cursor()
            if not self._conn.in_transaction:
                cur.execute("BEGIN IMMEDIATE")
            try:
                cur.execute(
                    """
                    INSERT OR IGNORE INTO rejected_records (
                        batch_id, raw_index, call_id, reason, recorded_at
                    )
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (batch_id, raw_index, rejected.call_id, rejected.reason, recorded_iso),
                )
                if cur.rowcount > 0:
                    self._append_log_in_tx(
                        cur,
                        event_type="RECORD_REJECTED",
                        call_id=rejected.call_id,
                        payload={
                            "batch_id": batch_id,
                            "raw_index": raw_index,
                            "reason": rejected.reason,
                        },
                        recorded_at=recorded_iso,
                    )
                self._pending_writes += 1
                if self._pending_writes >= self._commit_interval:
                    self._flush_locked()
            except Exception:
                self._conn.rollback()
                self._pending_writes = 0
                raise

    def list_active_audits(self) -> tuple[StoredAuditRecord, ...]:
        with self._lock:
            self._flush_locked()
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT call_id, input_hash, policy_version, model, prompt_version,
                       is_retryable, revision, result_json
                FROM audit_results
                ORDER BY id ASC
                """
            )
            rows = cur.fetchall()
            return tuple(
                StoredAuditRecord(
                    key=AuditLookupKey(
                        call_id=str(row["call_id"]),
                        input_hash=str(row["input_hash"]),
                        policy_version=str(row["policy_version"]),
                        model=str(row["model"]),
                        prompt_version=str(row["prompt_version"]),
                    ),
                    is_retryable=bool(row["is_retryable"]),
                    revision=int(row["revision"]),
                    result=AuditResult.model_validate_json(str(row["result_json"])),
                )
                for row in rows
            )

    def list_rejected(self, batch_id: str | None = None) -> tuple[RejectedRecord, ...]:
        with self._lock:
            self._flush_locked()
            cur = self._conn.cursor()
            if batch_id is None:
                cur.execute(
                    "SELECT call_id, raw_index, reason FROM rejected_records ORDER BY id ASC"
                )
            else:
                cur.execute(
                    """
                    SELECT call_id, raw_index, reason
                    FROM rejected_records
                    WHERE batch_id = ?
                    ORDER BY id ASC
                    """,
                    (batch_id,),
                )
            rows = cur.fetchall()
            return tuple(
                RejectedRecord(
                    call_id=str(row["call_id"]) if row["call_id"] is not None else None,
                    raw_index=None if int(row["raw_index"]) < 0 else int(row["raw_index"]),
                    reason=str(row["reason"]),
                )
                for row in rows
            )

    def verify_audit_log(self) -> AuditLogVerification:
        with self._lock:
            self._flush_locked()
            cur = self._conn.cursor()
            cur.execute("SELECT total_entries, head_hash FROM audit_log_checkpoint WHERE id = 1")
            ckpt = cur.fetchone()
            cur.execute(
                """
                SELECT seq, event_type, call_id, payload_json, recorded_at, prev_hash, row_hash
                FROM audit_log
                ORDER BY seq ASC
                """
            )
            rows = cur.fetchall()

            if ckpt is None:
                if not rows:
                    return AuditLogVerification(valid=True, total_entries=0, head_hash="GENESIS")
                return AuditLogVerification(
                    valid=False,
                    total_entries=len(rows),
                    head_hash="",
                    error="Missing audit_log_checkpoint row for non-empty audit_log.",
                )

            expected_total = int(ckpt["total_entries"])
            expected_head = str(ckpt["head_hash"])

            if len(rows) != expected_total:
                return AuditLogVerification(
                    valid=False,
                    total_entries=len(rows),
                    head_hash=expected_head,
                    error=(
                        f"Audit log row count mismatch: expected {expected_total}, "
                        f"found {len(rows)}."
                    ),
                )

            expected_seq = 1
            expected_prev = "GENESIS"
            for row in rows:
                seq = int(row["seq"])
                if seq != expected_seq:
                    return AuditLogVerification(
                        valid=False,
                        total_entries=len(rows),
                        head_hash=expected_head,
                        error=f"Non-contiguous seq: expected {expected_seq}, found {seq}.",
                    )
                prev_hash = str(row["prev_hash"])
                if prev_hash != expected_prev:
                    return AuditLogVerification(
                        valid=False,
                        total_entries=len(rows),
                        head_hash=expected_head,
                        error=f"Broken prev_hash at seq={seq}.",
                    )
                recomputed = compute_audit_log_row_hash(
                    seq=seq,
                    event_type=str(row["event_type"]),
                    call_id=str(row["call_id"]) if row["call_id"] is not None else None,
                    payload_json=str(row["payload_json"]),
                    recorded_at=str(row["recorded_at"]),
                    prev_hash=prev_hash,
                )
                row_hash = str(row["row_hash"])
                if row_hash != recomputed:
                    return AuditLogVerification(
                        valid=False,
                        total_entries=len(rows),
                        head_hash=expected_head,
                        error=f"Tampered row_hash at seq={seq}.",
                    )
                expected_seq += 1
                expected_prev = row_hash

            if expected_prev != expected_head:
                return AuditLogVerification(
                    valid=False,
                    total_entries=len(rows),
                    head_hash=expected_head,
                    error="Head hash mismatch against audit_log_checkpoint.",
                )

            return AuditLogVerification(
                valid=True,
                total_entries=len(rows),
                head_hash=expected_prev,
            )

    def close(self) -> None:
        with self._lock:
            self._flush_locked()
            self._conn.close()
