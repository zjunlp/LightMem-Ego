from __future__ import annotations

import json
from typing import Any

from contracts.event import AgentEvent
from .database import PlatformDatabase


class EventStore:
    def __init__(self, db: PlatformDatabase) -> None:
        self.db = db

    def append(self, event: AgentEvent) -> None:
        self.db.execute(
            """
            INSERT OR IGNORE INTO events (
                event_id, session_id, event_type, timestamp_ns,
                version, source, dedup_key, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.event_id,
                event.session_id,
                event.event_type,
                event.timestamp_ns,
                event.version,
                event.source,
                event.dedup_key,
                json.dumps(event.payload, ensure_ascii=False),
            ),
        )

    def list_by_session(self, session_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
        rows = self.db.fetchall(
            """
            SELECT event_id, session_id, event_type, timestamp_ns, version, source, dedup_key, payload_json
            FROM events
            WHERE session_id = ?
            ORDER BY seq DESC
            LIMIT ?
            """,
            (session_id, limit),
        )
        result = [
            {
                "event_id": r["event_id"],
                "session_id": r["session_id"],
                "event_type": r["event_type"],
                "timestamp_ns": r["timestamp_ns"],
                "version": r["version"],
                "source": r["source"],
                "dedup_key": r["dedup_key"],
                "payload": json.loads(r["payload_json"]),
            }
            for r in rows
        ]
        result.reverse()
        return result

    def delete_session_events(self, session_id: str) -> None:
        self.db.execute("DELETE FROM events WHERE session_id = ?", (session_id,))
