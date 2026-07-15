from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Dict, Optional


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return (self.hits / total) if total > 0 else 0.0


class ToolCache:
    """Deterministic SQLite cache keyed by canonical JSON request hash.

    Guarantees reproducible offline replay of retrieval and tool calls at zero
    marginal API/index cost once warmed.
    """

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0, check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tool_cache (
                cache_key TEXT PRIMARY KEY,
                namespace TEXT NOT NULL,
                request_json TEXT NOT NULL,
                response_json TEXT NOT NULL,
                created_at REAL NOT NULL
            )
            """
        )
        self._conn.commit()
        self.stats = CacheStats()

    @staticmethod
    def make_key(namespace: str, payload: Dict[str, Any]) -> str:
        canonical = json.dumps(
            {"namespace": namespace, "payload": payload},
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def get(self, namespace: str, payload: Dict[str, Any]) -> Optional[Any]:
        key = self.make_key(namespace, payload)
        with self._lock:
            row = self._conn.execute(
                "SELECT response_json FROM tool_cache WHERE cache_key = ?", (key,)
            ).fetchone()
            if row is None:
                self.stats.misses += 1
                return None
            self.stats.hits += 1
            return json.loads(row[0])

    def set(self, namespace: str, payload: Dict[str, Any], response: Any) -> str:
        key = self.make_key(namespace, payload)
        req_json = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        resp_json = json.dumps(response, ensure_ascii=False)
        with self._lock:
            self._conn.execute(
                """
                INSERT OR REPLACE INTO tool_cache
                    (cache_key, namespace, request_json, response_json, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (key, namespace, req_json, resp_json, time.time()),
            )
            self._conn.commit()
        return key

    def count(self, namespace: Optional[str] = None) -> int:
        if namespace is None:
            row = self._conn.execute("SELECT COUNT(*) FROM tool_cache").fetchone()
        else:
            row = self._conn.execute(
                "SELECT COUNT(*) FROM tool_cache WHERE namespace = ?", (namespace,)
            ).fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "ToolCache":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
