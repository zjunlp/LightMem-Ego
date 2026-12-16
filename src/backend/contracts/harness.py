from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Protocol, runtime_checkable

from .capabilities import HarnessCapabilities
from .event import AgentEvent
from .source import Observation


@dataclass
class IngestResult:
    accepted: bool
    status: str
    session_id: str
    stream_id: str
    sequence_id: int
    queue_depth: int = 0
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "status": self.status,
            "session_id": self.session_id,
            "stream_id": self.stream_id,
            "sequence_id": self.sequence_id,
            "queue_depth": self.queue_depth,
            "reason": self.reason,
        }


@dataclass
class QueryRequest:
    question: str
    session_id: str
    mode: str = "auto"
    include_evidence: bool = True
    max_evidence: int = 6
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryResponse:
    answer: str
    session_id: str
    evidence: list[dict[str, Any]] = field(default_factory=list)
    decision: str = "RESPONSE"
    model_used: str = ""
    latency_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "answer": self.answer,
            "session_id": self.session_id,
            "decision": self.decision,
            "model_used": self.model_used,
            "latency_ms": round(self.latency_ms, 2),
            "evidence": list(self.evidence),
            "metadata": dict(self.metadata),
        }


@runtime_checkable
class Harness(Protocol):
    """Minimal application-boundary Harness contract."""

    def capabilities(self) -> HarnessCapabilities: ...
    async def start(self) -> None: ...
    async def ingest(self, observation: Observation) -> IngestResult: ...
    async def query(self, request: QueryRequest) -> QueryResponse: ...
    def events(self) -> AsyncIterator[AgentEvent]: ...
    async def stop(self) -> None: ...
    def runtime_snapshot(self) -> dict[str, Any]: ...
