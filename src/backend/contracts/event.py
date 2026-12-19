from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any
import uuid


@dataclass
class AgentEvent:
    session_id: str
    event_type: str
    payload: dict[str, Any]
    event_id: str = field(default_factory=lambda: f"evt_{uuid.uuid4().hex[:12]}")
    timestamp_ns: int = field(default_factory=time.time_ns)
    version: int = 1
    source: str = "platform"
    dedup_key: str | None = None
    transient: bool = False  # live subscribers only, never saved to the event log

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "session_id": self.session_id,
            "event_type": self.event_type,
            "timestamp_ns": self.timestamp_ns,
            "version": self.version,
            "source": self.source,
            "dedup_key": self.dedup_key,
            "payload": self.payload,
        }
