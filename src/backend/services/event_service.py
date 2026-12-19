from __future__ import annotations

import asyncio
from collections import defaultdict
from typing import Any, AsyncIterator

from contracts.event import AgentEvent
from storage.event_store import EventStore


class EventService:
    """Session-scoped event persistence, deduplication, replay, and live fan-out (SSE / WebSocket)."""

    def __init__(self, event_store: EventStore) -> None:
        self.event_store = event_store
        self._subscribers: dict[str, set[asyncio.Queue[AgentEvent | None]]] = defaultdict(set)
        self._seen_ids: dict[str, set[str]] = defaultdict(set)

    async def publish(self, event: AgentEvent) -> None:
        seen = self._seen_ids[event.session_id]
        if event.event_id in seen:
            return
        seen.add(event.event_id)
        if len(seen) > 2048:
            seen.clear()
            seen.add(event.event_id)
        if not event.transient and event.event_type != "agent.response.delta":
            self.event_store.append(event)
        for q in list(self._subscribers.get(event.session_id, ())):
            if q.full():
                # Disconnect slow consumers. Durable events are replayed on reconnect.
                self._subscribers[event.session_id].discard(q)
                q.get_nowait()
                q.put_nowait(None)
            else:
                q.put_nowait(event)

    def list_events(self, session_id: str, *, limit: int = 100) -> list[dict[str, Any]]:
        return self.event_store.list_by_session(session_id, limit=limit)

    async def subscribe(self, session_id: str, *, replay_limit: int = 20) -> AsyncIterator[dict[str, Any]]:
        q: asyncio.Queue[AgentEvent | None] = asyncio.Queue(maxsize=256)
        self._subscribers[session_id].add(q)
        sent_ids: set[str] = set()
        try:
            for past in self.list_events(session_id, limit=replay_limit):
                sent_ids.add(past["event_id"])
                yield past
            while True:
                evt = await q.get()
                if evt is None:
                    break
                if evt.event_id in sent_ids:
                    continue
                yield evt.to_dict()
        finally:
            self._subscribers[session_id].discard(q)

    def close_session_subscribers(self, session_id: str) -> None:
        self._seen_ids.pop(session_id, None)
        for q in list(self._subscribers.pop(session_id, ())):
            if q.full():
                q.get_nowait()
            q.put_nowait(None)
