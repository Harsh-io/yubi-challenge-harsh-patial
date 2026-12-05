"""Persistent SQLite-backed LLM response cache for resumable evaluation."""

import sqlite3
import threading
from datetime import UTC, datetime
from pathlib import Path

from voice_guard.llm.schemas import LLMJudgeResponse


class SQLiteLLMCache:
    """SQLite WAL cache storing validated LLMJudgeResponse objects across runs."""

    def __init__(self, db_path: Path | str) -> None:
        self._db_path = Path(db_path)
        if str(self._db_path) != ":memory:":
            self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self._db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS llm_response_cache (
                    cache_key TEXT PRIMARY KEY,
                    response_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            self._conn.commit()

    def get(self, key: str) -> LLMJudgeResponse | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT response_json FROM llm_response_cache WHERE cache_key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            return LLMJudgeResponse.model_validate_json(str(row["response_json"]))

    def put(self, key: str, response: LLMJudgeResponse) -> None:
        now_iso = datetime.now(UTC).isoformat()
        payload = response.model_dump_json()
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO llm_response_cache (cache_key, response_json, created_at)
                VALUES (?, ?, ?)
                """,
                (key, payload, now_iso),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
