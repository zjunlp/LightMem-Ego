from __future__ import annotations

import asyncio
import os
from typing import Any, AsyncIterator

from contracts.capabilities import HarnessCapabilities
from contracts.errors import HarnessError
from contracts.event import AgentEvent
from contracts.harness import IngestResult, QueryRequest, QueryResponse
from contracts.memory import MemoryRecord
from contracts.source import Observation
from .runtime import EM2MemOnlineRuntime


def get_em2mem_capabilities() -> HarnessCapabilities:
    audio = os.getenv("EM2MEM_AUDIO_ASR_ENABLED", "1").lower() in {"1", "true", "on", "yes"}
    return HarnessCapabilities(
        id="em2mem_online",
        name="EM²Mem Online",
        version="1.0.0",
        description="Three-tier episodic/semantic/visual memory workbench (M_cur, M_st, M_lt) with evidence QA, memory graph, editing, and rollback.",
        modalities=("image", "video", "audio", "text") if audio else ("image", "video", "text"),
        supported_transports=("http_frame_audio", "video_chunks", "text_events"),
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

    persist_ingress_media = False

    def __init__(self, config: dict[str, Any]) -> None:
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

    async def memory_graph(self, scale: str) -> dict[str, Any]:
        from harnesses.em2mem_online.memory.view.graph_service import LongTermMemoryGraphService, MemoryGraphError

        directory = self.runtime.pipeline.directory
        service = LongTermMemoryGraphService(directory.parent, directory.name)
        try:
            return (await asyncio.to_thread(service.load, scale)).payload
        except MemoryGraphError as exc:
            raise HarnessError(exc.code, exc.status_code) from exc

    async def revise_memory(self, body: dict[str, Any], key: str, *, rollback: bool) -> dict[str, Any]:
        from harnesses.em2mem_online.memory.edit.service import MemoryEditError, MemoryEditService

        pipeline = self.runtime.pipeline
        service = MemoryEditService(pipeline.directory.parent, pipeline.sid, project_root=pipeline.project)
        async with self.runtime.querying, self.runtime.writing:
            try:
                result = await asyncio.to_thread(service.rollback if rollback else service.update, body, key)
            except MemoryEditError as exc:
                raise HarnessError(exc.code, exc.status_code) from exc
            if not result.replayed:
                await self.runtime.emit("memory.updated", action="rollback" if rollback else "updated", tier="M_lt")
            return result.payload

    async def list_memories(self, *, tier: str | None = None, limit: int = 100) -> list[MemoryRecord]:
        return await asyncio.to_thread(self.runtime.list_memories, tier=tier, limit=limit)

    async def search_memories(self, query: str, *, tier: str | None = None, limit: int = 8) -> list[MemoryRecord]:
        return await asyncio.to_thread(self.runtime.search_memories, query, tier=tier, limit=limit)

    async def get_memory(self, memory_id: str) -> MemoryRecord | None:
        return await asyncio.to_thread(self.runtime.get_memory, memory_id)

    async def update_memory(self, memory_id: str, content: str, metadata: dict[str, Any] | None = None) -> MemoryRecord | None:
        return await self.runtime.edit(memory_id, content)

    async def delete_memory(self, memory_id: str) -> bool:
        return bool(await self.runtime.edit(memory_id, None))


def create_em2mem_adapter(config: dict[str, Any]) -> EM2MemOnlineAdapter:
    return EM2MemOnlineAdapter(config)
