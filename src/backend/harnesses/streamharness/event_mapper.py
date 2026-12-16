from __future__ import annotations

from streamharness import AgentEvent as RuntimeAgentEvent
from contracts.event import AgentEvent as AppAgentEvent


def map_event(event: RuntimeAgentEvent) -> AppAgentEvent:
    return AppAgentEvent(
        event_id=event.event_id,
        session_id=event.session_id,
        event_type=event.event_type,
        timestamp_ns=event.timestamp_ns,
        version=event.version,
        source=event.source,
        dedup_key=event.dedup_key,
        payload=dict(event.payload),
    )
