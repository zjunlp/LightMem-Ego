from __future__ import annotations

import sqlite3
import threading
from pathlib import Path


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    title_revision INTEGER NOT NULL DEFAULT 0,
    profile_id TEXT,
    harness_id TEXT NOT NULL,
    harness_version TEXT NOT NULL,
    model_id TEXT NOT NULL,
    device_type TEXT NOT NULL,
    transport_id TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    stopped_at TEXT,
    frozen_config_json TEXT NOT NULL,
    capabilities_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS visitor_sessions (
    session_id TEXT PRIMARY KEY REFERENCES sessions(session_id) ON DELETE CASCADE,
    owner TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS visitor_by_owner ON visitor_sessions(owner);

CREATE TABLE IF NOT EXISTS devices (
    device_id TEXT PRIMARY KEY,
    device_type TEXT NOT NULL,
    name TEXT NOT NULL,
    session_id TEXT,
    capture_profile_json TEXT NOT NULL,
    telemetry_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS events (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT UNIQUE NOT NULL,
    session_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    timestamp_ns INTEGER NOT NULL,
    version INTEGER NOT NULL,
    source TEXT NOT NULL,
    dedup_key TEXT,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_events_session_seq ON events(session_id, seq);
"""


class PlatformDatabase:
    """Thread-safe SQLite metadata store for application sessions, devices, and events."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)
            columns = {row["name"] for row in self._conn.execute("PRAGMA table_info(sessions)")}
            if "title_revision" not in columns:
                self._conn.execute("ALTER TABLE sessions ADD COLUMN title_revision INTEGER NOT NULL DEFAULT 0")
            self._conn.commit()

    def execute(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur

    def fetchone(self, sql: str, params: tuple = ()) -> sqlite3.Row | None:
        with self._lock:
            cur = self._conn.execute(sql, params)
            return cur.fetchone()

    def fetchall(self, sql: str, params: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            cur = self._conn.execute(sql, params)
            return cur.fetchall()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
