from __future__ import annotations

from collections import defaultdict, deque
from typing import Any


class IngressMetrics:
    def __init__(self) -> None:
        self._received: dict[str, int] = defaultdict(int)
        self._dropped: dict[str, int] = defaultdict(int)
        self._rejected: dict[str, int] = defaultdict(int)
        self._bytes: dict[str, int] = defaultdict(int)
        self._latencies_ms: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=256))

    def record(self, session_id: str, *, accepted: bool, status: str, num_bytes: int, latency_ms: float) -> None:
        self._received[session_id] += 1
        self._bytes[session_id] += num_bytes
        self._latencies_ms[session_id].append(latency_ms)
        if status == "dropped_backpressure":
            self._dropped[session_id] += 1
        elif not accepted:
            self._rejected[session_id] += 1

    def for_session(self, session_id: str) -> dict[str, Any]:
        lats = sorted(self._latencies_ms.get(session_id) or [])
        p50 = round(lats[len(lats) // 2], 2) if lats else 0.0
        p95 = round(lats[min(len(lats) - 1, int(len(lats) * 0.95))], 2) if lats else 0.0
        return {
            "session_id": session_id,
            "received": self._received.get(session_id, 0),
            "dropped": self._dropped.get(session_id, 0),
            "rejected": self._rejected.get(session_id, 0),
            "bytes_ingested": self._bytes.get(session_id, 0),
            "ingest_p50_ms": p50,
            "ingest_p95_ms": p95,
        }
