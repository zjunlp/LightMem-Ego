from __future__ import annotations

import asyncio
import os
from itertools import islice

from config_values import env_bool
from contracts.errors import HarnessError
from contracts.event import AgentEvent
from contracts.harness import IngestResult
from harnesses.events import RuntimeEvents

from .model_context import QueryModel
from .pipeline import OnlinePipeline
from .qa import ask
from .records import OnlineRecords


class EM2MemOnlineRuntime(RuntimeEvents):
    """One EM²Mem stream per platform session. Worker queues remain disk based."""

    def __init__(self, config):
        super().__init__(config["session_id"], "em2mem_online")
        self.pipeline = OnlinePipeline(config)
        self.records = OnlineRecords(self.pipeline)
        self.model = None if config["model_provider"] == "mock" else QueryModel(
            config["model_id"], config["api_key"], config["base_url"], config["model_provider"] == "qwen_vl")
        self.preloader = None
        self.running = False
        self.writing = asyncio.Lock()
        self.querying = asyncio.Lock()
        self.sequences = {}
        self.received = self.answered = 0

    async def start(self):
        await asyncio.to_thread(self.pipeline.start)
        hosted = os.getenv("EM2MEM_TEXT_EMBED_BACKEND", "").strip().lower() == "openai"
        if self.model is not None and hosted and env_bool("EM2MEM_STREAM_PRELOAD", True):
            from .query.snapshot_preload import SnapshotPreloader

            self.preloader = SnapshotPreloader(self.pipeline.directory, self.model).start()
        self.running = True
        await self.emit("stream.status", status="started", model_id=self.pipeline.model)

    async def stop(self):
        self.running = False
        async with self.querying, self.writing:
            try:
                await asyncio.to_thread(self.pipeline.stop)
            finally:
                try:
                    if self.preloader is not None:
                        await asyncio.to_thread(self.preloader.close)
                    if self.model is not None:
                        await self.model.close()
                finally:
                    await self.finish()

    async def ingest(self, obs):
        def ack(status, reason=""):
            return IngestResult(status == "accepted", status, self.session_id, obs.stream_id,
                                obs.sequence_id, reason=reason)
        if not self.running:
            return ack("rejected_closed")
        if self.writing.locked():
            return ack("backpressure", "Previous media write still in progress.")
        async with self.writing:
            key = obs.source_id, obs.stream_id, obs.modality
            if obs.sequence_id <= self.sequences.get(key, -1):
                return ack("outdated_dropped", "Duplicate or out-of-order sequence.")
            status = await asyncio.to_thread(self.pipeline.ingest, obs)
            if status == "accepted":
                self.sequences[key] = obs.sequence_id
                self.received += 1
                await self.emit("memory.updated", action="ingested", modality=obs.modality,
                                stream_id=obs.stream_id, sequence_id=obs.sequence_id)
            return ack(status)

    async def query(self, request):
        if not self.running or self.querying.locked():
            raise HarnessError("Session is closed or busy.", 409)
        async with self.querying:
            # A cancelled HTTP request cannot stop a running worker thread.
            # Keep the session lock until it stops using the cached client.
            loop = asyncio.get_running_loop()

            def publish(text, reset):
                # A slow consumer may miss previews. Preserve room for the
                # authoritative final answer and never block the model thread.
                if self.running and self._events.qsize() < self._events.maxsize - 1:
                    self._events.put_nowait(AgentEvent(self.session_id, "agent.response.delta",
                                                       {"text": text, "reset": reset}, source=self.source))

            def send_delta(text, reset):
                loop.call_soon_threadsafe(publish, text, reset)

            job = asyncio.create_task(asyncio.to_thread(
                ask, self.pipeline, self.records, self.model, request, send_delta))
            try:
                response = await asyncio.shield(job)
            except asyncio.CancelledError:
                await asyncio.gather(job, return_exceptions=True)
                raise
            await self.emit("agent.response", question=request.question, answer=response.answer,
                            model_used=response.model_used, latency_ms=response.latency_ms)
            self.answered += 1
            return response

    def runtime_snapshot(self):
        return {"session_id": self.session_id, "harness_id": self.source, "running": self.running,
                "model_id": self.pipeline.model, "observations_received": self.received,
                "queries_answered": self.answered, "input_mode": self.pipeline.mode,
                "m_cur_state": self.pipeline.current.get_state(), "m_st_state": self.pipeline.short.get_state()}

    def list_memories(self, *, tier=None, limit=100):
        return list(islice(self.records.records(tier, limit=limit), max(0, limit)))

    def search_memories(self, query, *, tier=None, limit=8):
        needle = query.casefold()
        return list(islice((m for m in self.records.records(tier) if needle in m.content.casefold()),
                           max(0, limit)))

    def get_memory(self, memory_id):
        return next((m for m in self.records.records() if m.memory_id == memory_id), None)

    async def edit(self, mid, content):
        async with self.querying, self.writing:
            record = await asyncio.to_thread(self.records.edit, mid, content)
            if record:
                await self.emit("memory.updated", action="deleted" if content is None else "updated", memory_id=mid)
            return record
