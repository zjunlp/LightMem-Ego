from __future__ import annotations

import asyncio
import base64
from collections import deque
import os
import time
from typing import Any, AsyncIterator
import uuid

import httpx

from contracts.capabilities import HarnessCapabilities
from contracts.event import AgentEvent
from contracts.harness import IngestResult, QueryRequest, QueryResponse
from contracts.memory import MemoryRecord
from contracts.source import Observation


class EM2MemOnlineRuntime:
    """
    Runtime bridge for EM²Mem Online (M_cur, M_st, M_lt).
    Integrates with existing online_sessions artifacts when present and provides
    a direct OpenAI-compatible VLM path so sessions work out-of-the-box without requiring
    separate GPU worker processes.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = dict(config)
        self.session_id = str(config.get("session_id") or f"em2_{uuid.uuid4().hex[:8]}")
        self.model_id = str(config.get("model_id") or os.getenv("EM2MEM_QUERY_RESPOND_MODEL", "gpt-4o-mini"))
        self.model_provider = str(config.get("model_provider") or ("mock" if self.model_id == "mock-vlm" else "openai_compatible"))
        self.api_key = str(config.get("api_key") or os.getenv("OPENAI_API_KEY", ""))
        self.base_url = str(config.get("base_url") or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self._running = False
        self._memories: dict[str, MemoryRecord] = {}
        self._recent_frames: deque[tuple[str, bytes, str, int]] = deque(maxlen=12)
        self._subscribers: set[asyncio.Queue[AgentEvent | None]] = set()
        self._obs_count = 0
        self._query_count = 0

    async def start(self) -> None:
        self._running = True
        await self._emit(
            AgentEvent(
                session_id=self.session_id,
                event_type="stream.status",
                source="em2mem_online",
                payload={"status": "started", "harness": "em2mem_online", "model_id": self.model_id},
            )
        )

    async def stop(self) -> None:
        self._running = False
        await self._emit(
            AgentEvent(
                session_id=self.session_id,
                event_type="stream.status",
                source="em2mem_online",
                payload={"status": "stopped", "harness": "em2mem_online"},
            )
        )
        for q in list(self._subscribers):
            q.put_nowait(None)

    async def _emit(self, event: AgentEvent) -> None:
        for q in list(self._subscribers):
            q.put_nowait(event)

    async def events(self) -> AsyncIterator[AgentEvent]:
        q: asyncio.Queue[AgentEvent | None] = asyncio.Queue()
        self._subscribers.add(q)
        try:
            while True:
                item = await q.get()
                if item is None:
                    break
                yield item
        finally:
            self._subscribers.discard(q)

    async def _call_openai_vlm(self, messages: list[dict[str, Any]], max_tokens: int = 400) -> str:
        if self.model_provider == "mock" or not self.api_key:
            return ""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model_id,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": max_tokens,
        }
        async with httpx.AsyncClient(timeout=45.0) as client:
            resp = await client.post(f"{self.base_url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
        choices = data.get("choices") or []
        if not choices:
            return ""
        content = choices[0].get("message", {}).get("content", "")
        if isinstance(content, list):
            return "\n".join(str(p.get("text", "")) for p in content if isinstance(p, dict)).strip()
        return str(content).strip()

    async def ingest(self, observation: Observation) -> IngestResult:
        if not self._running:
            return IngestResult(
                accepted=False,
                status="rejected_closed",
                session_id=observation.session_id,
                stream_id=observation.stream_id,
                sequence_id=observation.sequence_id,
                reason="EM2MemOnlineRuntime is stopped.",
            )

        self._obs_count += 1
        content = ""
        tier = "M_cur"
        if observation.payload_text:
            content = observation.payload_text.strip()
            tier = "M_st"
        elif observation.modality == "image" and observation.payload_bytes:
            self._recent_frames.append(
                (
                    observation.payload_ref or f"frame-{observation.sequence_id}",
                    observation.payload_bytes,
                    observation.encoding or "jpeg",
                    observation.arrival_timestamp_ns,
                )
            )
            content = str(observation.metadata.get("caption") or f"Captured frame #{observation.sequence_id} ({len(observation.payload_bytes)} bytes)")
        else:
            content = f"Ingested {observation.modality} chunk #{observation.sequence_id} on {observation.stream_id}"

        mem_id = f"em2_{uuid.uuid4().hex[:10]}"
        record = MemoryRecord(
            memory_id=mem_id,
            session_id=self.session_id,
            tier=tier,
            content=content,
            timestamp_ns=observation.arrival_timestamp_ns,
            stream_id=observation.stream_id,
            payload_ref=observation.payload_ref,
            editable=True,
            metadata={"modality": observation.modality, "sequence_id": observation.sequence_id},
        )
        self._memories[mem_id] = record
        await self._emit(
            AgentEvent(
                session_id=self.session_id,
                event_type="memory.updated",
                source="em2mem_online",
                payload={"action": "created", "memory": record.to_dict()},
            )
        )
        return IngestResult(
            accepted=True,
            status="accepted",
            session_id=observation.session_id,
            stream_id=observation.stream_id,
            sequence_id=observation.sequence_id,
            queue_depth=len(self._recent_frames),
        )

    async def query(self, request: QueryRequest) -> QueryResponse:
        t0 = time.perf_counter()
        self._query_count += 1
        memories = sorted(self._memories.values(), key=lambda m: m.timestamp_ns, reverse=True)[: request.max_evidence]
        evidence = [
            {
                "evidence_id": m.memory_id,
                "modality": str(m.metadata.get("modality") or m.tier),
                "timestamp_ns": m.timestamp_ns,
                "summary": m.content,
                "stream_id": m.stream_id,
                "payload_ref": m.payload_ref,
            }
            for m in memories
        ]

        answer = ""
        if self.model_provider != "mock" and self.api_key:
            evidence_text = "\n".join(f"- [{m.tier}] {m.content}" for m in memories) or "(No memory records yet.)"
            parts: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": f"EM²Mem Online Memory Context:\n{evidence_text}\n\nQuestion: {request.question}",
                }
            ]
            for _, raw_bytes, enc, _ in list(self._recent_frames)[-4:]:
                mime = "image/jpeg" if enc.lower() in {"jpg", "jpeg"} else f"image/{enc.lower()}"
                b64 = base64.b64encode(raw_bytes).decode("ascii")
                parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            try:
                answer = await self._call_openai_vlm(
                    [
                        {
                            "role": "system",
                            "content": "You are EM²Mem Online, an event-centric multimodal memory assistant. Ground your reply in the provided memories and frames.",
                        },
                        {"role": "user", "content": parts},
                    ]
                )
            except Exception as exc:
                answer = f"[EM²Mem Fallback] Failed calling {self.model_id}: {exc}"

        if not answer:
            if memories:
                answer = f"[EM²Mem Online · {self.model_id}] Grounded on {len(memories)} memory item(s): {memories[0].content}"
            else:
                answer = f"[EM²Mem Online · {self.model_id}] Session has no observations yet for '{request.question}'."

        latency_ms = (time.perf_counter() - t0) * 1000.0
        await self._emit(
            AgentEvent(
                session_id=self.session_id,
                event_type="agent.response",
                source="em2mem_online",
                payload={
                    "question": request.question,
                    "answer": answer,
                    "model_used": self.model_id,
                    "latency_ms": round(latency_ms, 2),
                },
            )
        )
        return QueryResponse(
            answer=answer,
            session_id=self.session_id,
            evidence=evidence if request.include_evidence else [],
            decision="RESPONSE",
            model_used=self.model_id,
            latency_ms=latency_ms,
        )

    def list_memories(self, *, tier: str | None = None, limit: int = 100) -> list[MemoryRecord]:
        items = list(self._memories.values())
        if tier:
            items = [m for m in items if m.tier == tier]
        items.sort(key=lambda m: m.timestamp_ns, reverse=True)
        return items[:limit]

    def search_memories(self, query: str, *, tier: str | None = None, limit: int = 8) -> list[MemoryRecord]:
        q = query.lower().strip()
        items = self.list_memories(tier=tier, limit=500)
        if not q:
            return items[:limit]
        matched = [m for m in items if any(tok in m.content.lower() for tok in q.split())]
        return (matched or items)[:limit]

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        return self._memories.get(memory_id)

    def update_memory(self, memory_id: str, content: str, metadata: dict[str, Any] | None = None) -> MemoryRecord | None:
        rec = self._memories.get(memory_id)
        if not rec:
            return None
        rec.content = content
        rec.version += 1
        rec.timestamp_ns = time.time_ns()
        if metadata:
            rec.metadata.update(metadata)
        return rec

    def delete_memory(self, memory_id: str) -> bool:
        return self._memories.pop(memory_id, None) is not None

    def runtime_snapshot(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "harness_id": "em2mem_online",
            "running": self._running,
            "model_id": self.model_id,
            "observations_received": self._obs_count,
            "queries_answered": self._query_count,
            "memory_count": len(self._memories),
            "buffered_frames": len(self._recent_frames),
        }
