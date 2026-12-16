from __future__ import annotations

from typing import Any, AsyncIterator

from contracts.capabilities import HarnessCapabilities
from contracts.event import AgentEvent
from contracts.harness import IngestResult, QueryRequest, QueryResponse
from contracts.memory import MemoryRecord
from contracts.source import Observation
from .runtime import EM2MemOnlineRuntime


def get_em2mem_capabilities() -> HarnessCapabilities:
    return HarnessCapabilities(
        id="em2mem_online",
        name="EM²Mem Online",
        version="1.0.0",
        description="Three-tier episodic/semantic/visual memory workbench (M_cur, M_st, M_lt) with evidence QA, memory graph, editing, and rollback.",
        modalities=("image", "video", "audio", "text"),
        supported_transports=("http_frame_audio", "video_chunks", "webrtc_whip", "rtmp", "file_replay", "text_events"),
        supports_proactive=False,
        supports_tasks=False,
        supports_memory_read=True,
        supports_memory_edit=True,
        supports_memory_graph=True,
        supports_streaming_events=True,
        default_model="gpt-4o-mini",
    )


class EM2MemOnlineAdapter:
    """Application Harness Adapter wrapping the EM²Mem Online runtime."""

    def __init__(self, config: dict[str, Any]) -> None:
        self._config = dict(config)
        self.runtime = EM2MemOnlineRuntime(config)

    def capabilities(self) -> HarnessCapabilities:
        return get_em2mem_capabilities()

    async def start(self) -> None:
        await self.runtime.start()

    async def ingest(self, observation: Observation) -> IngestResult:
        return await self.runtime.ingest(observation)

    async def query(self, request: QueryRequest) -> QueryResponse:
        return await self.runtime.query(request)

    async def events(self) -> AsyncIterator[AgentEvent]:
        async for evt in self.runtime.events():
            yield evt

    async def stop(self) -> None:
        await self.runtime.stop()

    def runtime_snapshot(self) -> dict[str, Any]:
        return self.runtime.runtime_snapshot()

    async def list_memories(self, *, tier: str | None = None, limit: int = 100) -> list[MemoryRecord]:
        return self.runtime.list_memories(tier=tier, limit=limit)

    async def search_memories(self, query: str, *, tier: str | None = None, limit: int = 8) -> list[MemoryRecord]:
        return self.runtime.search_memories(query, tier=tier, limit=limit)

    async def get_memory(self, memory_id: str) -> MemoryRecord | None:
        return self.runtime.get_memory(memory_id)

    async def update_memory(self, memory_id: str, content: str, metadata: dict[str, Any] | None = None) -> MemoryRecord | None:
        return self.runtime.update_memory(memory_id, content, metadata=metadata)

    async def delete_memory(self, memory_id: str) -> bool:
        return self.runtime.delete_memory(memory_id)


def create_em2mem_adapter(config: dict[str, Any]) -> EM2MemOnlineAdapter:
    return EM2MemOnlineAdapter(config)
