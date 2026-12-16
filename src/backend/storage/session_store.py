from __future__ import annotations

import json
from typing import Any

from .database import PlatformDatabase


class SessionStore:
    def __init__(self, db: PlatformDatabase) -> None:
        self.db = db

    @staticmethod
    def _row_to_dict(row: Any) -> dict[str, Any]:
        return {
            "session_id": row["session_id"],
            "title": row["title"],
            "title_revision": row["title_revision"],
            "profile_id": row["profile_id"],
            "harness_id": row["harness_id"],
            "harness_version": row["harness_version"],
            "model_id": row["model_id"],
            "device_type": row["device_type"],
            "transport_id": row["transport_id"],
            "status": row["status"],
            "created_at": row["created_at"],
            "stopped_at": row["stopped_at"],
            "frozen_config": json.loads(row["frozen_config_json"]),
            "capabilities": json.loads(row["capabilities_json"]),
        }

    def save(self, record: dict[str, Any]) -> dict[str, Any]:
        self.db.execute(
            """
            INSERT OR REPLACE INTO sessions (
                session_id, title, profile_id, harness_id, harness_version,
                model_id, device_type, transport_id, status, created_at,
                stopped_at, frozen_config_json, capabilities_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                record["session_id"],
                record.get("title") or record["session_id"],
                record.get("profile_id"),
                record["harness_id"],
                record.get("harness_version", "0.1.0"),
                record["model_id"],
                record.get("device_type", "browser"),
                record["transport_id"],
                record["status"],
                record["created_at"],
                record.get("stopped_at"),
                json.dumps(record.get("frozen_config") or {}, ensure_ascii=False),
                json.dumps(record.get("capabilities") or {}, ensure_ascii=False),
            ),
        )
        return record

    def get(self, session_id: str) -> dict[str, Any] | None:
        row = self.db.fetchone("SELECT * FROM sessions WHERE session_id = ?", (session_id,))
        return self._row_to_dict(row) if row else None

    def list(self, *, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.db.fetchall("SELECT * FROM sessions ORDER BY created_at DESC LIMIT ?", (limit,))
        return [self._row_to_dict(r) for r in rows]

    def assign_owner(self, sid, owner):
        self.db.execute("INSERT INTO visitor_sessions VALUES (?, ?)", (sid, owner))

    def is_owner(self, sid, owner):
        return self.db.fetchone("SELECT 1 FROM visitor_sessions WHERE session_id=? AND owner=?", (sid, owner)) is not None

    def for_owner(self, owner, limit):
        rows = self.db.fetchall(
            "SELECT s.* FROM sessions s JOIN visitor_sessions v USING(session_id) "
            "WHERE v.owner=? ORDER BY s.created_at DESC LIMIT ?", (owner, max(1, min(limit, 100))))
        return [self._row_to_dict(row) for row in rows]

    def rename(self, session_id: str, title: str, expected_revision: int) -> bool:
        cursor = self.db.execute(
            "UPDATE sessions SET title = ?, title_revision = title_revision + 1 "
            "WHERE session_id = ? AND title_revision = ?",
            (title, session_id, expected_revision),
        )
        return cursor.rowcount == 1

    def update_status(self, session_id: str, status: str, *, stopped_at: str | None = None) -> None:
        self.db.execute(
            "UPDATE sessions SET status = ?, stopped_at = COALESCE(?, stopped_at) WHERE session_id = ?",
            (status, stopped_at, session_id),
        )

    def delete(self, session_id: str) -> bool:
        cur = self.db.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        return cur.rowcount > 0
