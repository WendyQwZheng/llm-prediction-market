"""Disk cache for LLM responses (SQLite, one file).

Same provider + model + temperature + prompts + sample id -> same stored
answer. This makes experiments reproducible and lets you re-run analysis
or resume an interrupted experiment without paying for calls twice.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from pathlib import Path


class ResponseCache:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, text TEXT NOT NULL)")
        self._db.commit()

    @staticmethod
    def _key(parts: list[str]) -> str:
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()

    def get(self, parts: list[str]) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT text FROM responses WHERE key = ?", (self._key(parts),)).fetchone()
        return row[0] if row else None

    def put(self, parts: list[str], text: str) -> None:
        with self._lock:
            self._db.execute("INSERT OR REPLACE INTO responses VALUES (?, ?)", (self._key(parts), text))
            self._db.commit()
