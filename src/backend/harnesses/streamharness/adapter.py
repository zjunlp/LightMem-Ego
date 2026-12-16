from __future__ import annotations

from typing import Any, AsyncIterator

from streamharness import QueryRequest as RuntimeQueryRequest, StreamingAgent

from contracts.capabilities import HarnessCapabilities
from contracts.event import AgentEvent
from contracts.harness import IngestResult, QueryRequest, QueryResponse
from contracts.memory import MemoryRecord
from contracts.source import Observation
from contracts.tasks import TaskRecord
from .config import map_config
from .event_mapper import map_event
from .memory_mapper import map_memory_record, map_task_record
from .observation_mapper import map_observation


class StreamHarnessAdapter:
    """Thin application adapter delegating all cognitive/streaming logic to the installed streamharness package."""

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = dict(config)
        self.agent = StreamingAgent(config=map_config(config))

    def capabilities(self) -> HarnessCapabilities:
        raw = self.agent.capabilities()
        return HarnessCapabilities(
            id="streamharness",
            name="StreamHarness",
            version=str(raw.get("version", "0.1.0")),
            description="Standalone streaming proactive multimodal Agent Harness runtime.",
            modalities=tuple(raw.get("modalities") or ("text", "image", "audio")),
            supported_transports=("http_frame_audio", "file_replay", "text_events", "webrtc_whip"),
            supports_proactive=bool(raw.get("supports_proactive", True)),
            supports_tasks=bool(raw.get("supports_tasks", True)),
            supports_memory_read=bool(raw.get("supports_memory_read", True)),
            supports_memory_edit=bool(raw.get("supports_memory_edit", True)),
            supports_memory_graph=False,
            supports_streaming_events=True,
            default_model=str(self._config.get("model_id") or "gpt-4o-mini"),
            metadata={"model": raw.get("model", {})},
        )

    async def start(self) -> None:
        await self.agent.start()

    async def ingest(self, observation: Observation) -> IngestResult:
        ack = await self.agent.ingest(map_observation(observation))
        return IngestResult(
            accepted=ack.accepted,
            status=ack.status,
            session_id=observation.session_id,
            stream_id=ack.stream_id,
            sequence_id=ack.sequence_id,
            queue_depth=ack.queue_depth,
            reason=ack.reason,
        )

    async def query(self, request: QueryRequest) -> QueryResponse:
        resp = await self.agent.query(
            RuntimeQueryRequest(
                question=request.question,
                session_id=request.session_id,
                mode=request.mode,
                include_evidence=request.include_evidence,
                max_evidence=request.max_evidence,
                metadata=dict(request.metadata),
            )
        )
        return QueryResponse(
            answer=resp.answer,
            session_id=resp.session_id,
            evidence=[e.to_dict() for e in resp.evidence],
            decision=resp.decision,
            model_used=resp.model_used,
            latency_ms=resp.latency_ms,
            metadata=dict(resp.metadata),
        )

    async def evaluate_proactive(self, hint: str = "") -> dict[str, Any]:
        return await self.agent.evaluate_proactive(hint=hint)

    async def events(self) -> AsyncIterator[AgentEvent]:
        async for evt in self.agent.events(replay_recent=0):
            yield map_event(evt)

    async def stop(self) -> None:
        await self.agent.stop()

    def runtime_snapshot(self) -> dict[str, Any]:
        return self.agent.runtime_snapshot()

    # Optional MemoryProvider implementation
    async def list_memories(self, *, tier: str | None = None, limit: int = 100) -> list[MemoryRecord]:
        return [map_memory_record(r) for r in self.agent.list_memories(tier=tier, limit=limit)]

    async def search_memories(self, query: str, *, tier: str | None = None, limit: int = 8) -> list[MemoryRecord]:
        return [map_memory_record(r) for r in self.agent.search_memories(query, tier=tier, limit=limit)]

    async def get_memory(self, memory_id: str) -> MemoryRecord | None:
        rec = self.agent.get_memory(memory_id)
        return map_memory_record(rec) if rec else None

    async def update_memory(self, memory_id: str, content: str, metadata: dict[str, Any] | None = None) -> MemoryRecord | None:
        rec = await self.agent.update_memory(memory_id, content, metadata=metadata)
        return map_memory_record(rec) if rec else None

    async def delete_memory(self, memory_id: str) -> bool:
        return await self.agent.delete_memory(memory_id)

    # Optional TaskProvider implementation
    async def create_task(
        self,
        title: str,
        instruction: str,
        *,
        trigger_keywords: list[str] | None = None,
        expires_at_ns: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TaskRecord:
        task = await self.agent.create_task(
            title=title,
            instruction=instruction,
            trigger_keywords=trigger_keywords,
            expires_at_ns=expires_at_ns,
            metadata=metadata,
        )
        return map_task_record(task)

    async def cancel_task(self, task_id: str) -> TaskRecord | None:
        task = await self.agent.cancel_task(task_id)
        return map_task_record(task) if task else None

    async def list_tasks(self, *, active_only: bool = False) -> list[TaskRecord]:
        return [map_task_record(t) for t in self.agent.list_tasks(active_only=active_only)]
