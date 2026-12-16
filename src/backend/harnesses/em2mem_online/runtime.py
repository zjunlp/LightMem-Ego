from __future__ import annotations

import asyncio
import base64
import os
from pathlib import Path
import re
import time
from typing import Any, AsyncIterator
import uuid

import httpx

from contracts.event import AgentEvent
from contracts.harness import IngestResult, QueryRequest, QueryResponse
from contracts.memory import MemoryRecord
from contracts.source import Observation
from online_current.mcur_store import MCurStore
from online_pipeline.frame_stream import FrameStreamStore
from online_preprocess.io_utils import utc_now_iso, write_json_atomic, write_status
from online_qa_history import append_qa_history
from online_short_term.mst_store import MSTStore


def _tokenize(text: str) -> set[str]:
    tokens = set(re.findall(r"[a-zA-Z0-9_]+", text.lower()))
    cjk = re.findall(r"[\u4e00-\u9fff]", text)
    tokens.update(cjk)
    for i in range(len(cjk) - 1):
        tokens.add(cjk[i] + cjk[i + 1])
    return tokens


class EM2MemOnlineRuntime:
    """
    Real EM²Mem Online Runtime integrated with on-disk three-tier stores:
      - FrameStreamStore (online_sessions/<sid>/stream/)
      - MCurStore        (online_sessions/<sid>/current/)
      - MSTStore         (online_sessions/<sid>/short_term/)
      - M_lt view        (online_memory_view when long-term memory exists)
      - QA History       (online_qa_history)

    Sessions created via the v2 Harness interface are immediately visible to
    legacy EM²Mem endpoints (/session/{id}/current, /session/{id}/short_term,
    /session/{id}/qa_history, /session/{id}/status) and vice versa.
    """

    def __init__(self, config: dict[str, Any]) -> None:
        self.config = dict(config)
        self.session_id = str(
            config.get("existing_session_id")
            or config.get("session_id")
            or f"em2_{uuid.uuid4().hex[:8]}"
        )
        default_root = Path(__file__).resolve().parents[2] / "online_sessions"
        sessions_root = Path(
            config.get("sessions_root")
            or os.getenv("LIGHTMEM_MEDIA_ROOT")
            or default_root
        )
        self.session_dir = sessions_root / self.session_id
        self.model_id = str(config.get("model_id") or os.getenv("EM2MEM_QUERY_RESPOND_MODEL", "gpt-4o-mini"))
        self.model_provider = str(
            config.get("model_provider") or ("mock" if self.model_id == "mock-vlm" else "openai_compatible")
        )
        self.api_key = str(config.get("api_key") or os.getenv("OPENAI_API_KEY", ""))
        self.base_url = str(config.get("base_url") or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")

        self.frame_store = FrameStreamStore(self.session_dir)
        self.mcur_store = MCurStore(self.session_dir)
        self.mst_store = MSTStore(self.session_dir)

        self._running = False
        self._started_mono = time.monotonic()
        self._subscribers: set[asyncio.Queue[AgentEvent | None]] = set()
        self._obs_count = 0
        self._query_count = 0

    async def start(self) -> None:
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.frame_store.initialize(
            stream_id=f"stream_{self.session_id}",
            input_mode="frame_audio_stream",
        )
        meta_path = self.session_dir / "metadata.json"
        if not meta_path.exists():
            write_json_atomic(
                meta_path,
                {
                    "session_id": self.session_id,
                    "harness_id": "em2mem_online",
                    "model_id": self.model_id,
                    "input_mode": "frame_audio_stream",
                    "created_at": utc_now_iso(),
                },
            )
        write_status(
            session_dir=self.session_dir,
            session_id=self.session_id,
            status="running",
            stage="stream_active",
            progress=10,
            error=None,
        )
        self._running = True
        self._started_mono = time.monotonic()
        await self._emit(
            AgentEvent(
                session_id=self.session_id,
                event_type="stream.status",
                source="em2mem_online",
                payload={
                    "status": "started",
                    "harness": "em2mem_online",
                    "model_id": self.model_id,
                    "session_dir": str(self.session_dir),
                },
            )
        )

    async def stop(self) -> None:
        self._running = False
        if self.session_dir.exists():
            write_status(
                session_dir=self.session_dir,
                session_id=self.session_id,
                status="completed",
                stage="stream_ended",
                progress=100,
                error=None,
            )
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

    def _elapsed_sec(self) -> float:
        return round(max(0.0, time.monotonic() - self._started_mono) + self._obs_count * 0.5, 3)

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
        rel_sec = self._elapsed_sec()
        mem_record: MemoryRecord | None = None

        if observation.modality == "image" and observation.payload_bytes:
            ext = (observation.encoding or "jpg").lower().lstrip(".")
            if ext == "jpeg":
                ext = "jpg"
            self.frame_store.frames_dir.mkdir(parents=True, exist_ok=True)
            frame_name = f"frame_{observation.sequence_id:06d}_{uuid.uuid4().hex[:6]}.{ext}"
            frame_abs = self.frame_store.frames_dir / frame_name
            frame_abs.write_bytes(observation.payload_bytes)
            rel_path = str(frame_abs.relative_to(self.session_dir)).replace("\\", "/")

            # Persist directly into EM2Mem M_cur store
            self.mcur_store.update_from_chunk(
                chunk_info={"start_time": max(0.0, rel_sec - 1.0), "end_time": rel_sec},
                frames=[
                    {
                        "timestamp": rel_sec,
                        "path": rel_path,
                        "source_path": rel_path,
                        "diff_score": 0.5,
                        "created_at": utc_now_iso(),
                    }
                ],
                transcript_segments=[],
            )
            caption = str(
                observation.metadata.get("caption")
                or f"Captured frame #{observation.sequence_id} ({len(observation.payload_bytes)} bytes)"
            )
            evt_id = f"mst_frame_{observation.sequence_id:06d}_{uuid.uuid4().hex[:6]}"
            self.mst_store.append_events(
                [
                    {
                        "event_id": evt_id,
                        "session_id": self.session_id,
                        "start_time": rel_sec,
                        "end_time": rel_sec,
                        "caption": caption,
                        "refined_caption": caption,
                        "transcript": "",
                        "keyframes": [{"timestamp": rel_sec, "path": rel_path, "role": "latest"}],
                        "status": "provisional",
                        "source": observation.source_id,
                    }
                ]
            )
            mem_record = MemoryRecord(
                memory_id=evt_id,
                session_id=self.session_id,
                tier="M_cur",
                content=caption,
                timestamp_ns=observation.arrival_timestamp_ns,
                stream_id=observation.stream_id,
                payload_ref=rel_path,
                editable=True,
                metadata={"modality": "image", "sequence_id": observation.sequence_id, "frame_path": rel_path},
            )

        elif observation.modality == "audio" and observation.payload_bytes:
            audio_dir = self.session_dir / "stream" / "audio"
            audio_dir.mkdir(parents=True, exist_ok=True)
            ext = (observation.encoding or "wav").lower().lstrip(".")
            audio_path = audio_dir / f"audio_{observation.sequence_id:06d}_{uuid.uuid4().hex[:6]}.{ext}"
            audio_path.write_bytes(observation.payload_bytes)
            rel_path = str(audio_path.relative_to(self.session_dir)).replace("\\", "/")
            evt_id = f"mst_audio_{observation.sequence_id:06d}_{uuid.uuid4().hex[:6]}"
            caption = f"Ingested audio chunk #{observation.sequence_id} ({len(observation.payload_bytes)} bytes)"
            self.mst_store.append_events(
                [
                    {
                        "event_id": evt_id,
                        "session_id": self.session_id,
                        "start_time": rel_sec,
                        "end_time": rel_sec,
                        "caption": caption,
                        "transcript": "",
                        "status": "provisional",
                        "source": observation.source_id,
                    }
                ]
            )
            mem_record = MemoryRecord(
                memory_id=evt_id,
                session_id=self.session_id,
                tier="M_st",
                content=caption,
                timestamp_ns=observation.arrival_timestamp_ns,
                stream_id=observation.stream_id,
                payload_ref=rel_path,
                editable=True,
                metadata={"modality": "audio", "sequence_id": observation.sequence_id},
            )

        else:
            text_val = (observation.payload_text or "").strip() or f"Ingested {observation.modality} #{observation.sequence_id}"
            evt_id = f"mst_evt_{observation.sequence_id:06d}_{uuid.uuid4().hex[:6]}"
            # Write to both M_cur transcript window and M_st persistent store
            self.mcur_store.update_from_chunk(
                chunk_info={"start_time": max(0.0, rel_sec - 1.0), "end_time": rel_sec},
                frames=[],
                transcript_segments=[{"start": rel_sec, "end": rel_sec, "text": text_val}],
            )
            self.mst_store.append_events(
                [
                    {
                        "event_id": evt_id,
                        "session_id": self.session_id,
                        "start_time": rel_sec,
                        "end_time": rel_sec,
                        "caption": text_val,
                        "refined_caption": text_val,
                        "transcript": text_val,
                        "status": "final",
                        "source": observation.source_id,
                    }
                ]
            )
            mem_record = MemoryRecord(
                memory_id=evt_id,
                session_id=self.session_id,
                tier="M_st",
                content=text_val,
                timestamp_ns=observation.arrival_timestamp_ns,
                stream_id=observation.stream_id,
                payload_ref=observation.payload_ref,
                editable=True,
                metadata={"modality": observation.modality, "sequence_id": observation.sequence_id},
            )

        if mem_record:
            await self._emit(
                AgentEvent(
                    session_id=self.session_id,
                    event_type="memory.updated",
                    source="em2mem_online",
                    payload={"action": "created", "memory": mem_record.to_dict()},
                )
            )
        return IngestResult(
            accepted=True,
            status="accepted",
            session_id=observation.session_id,
            stream_id=observation.stream_id,
            sequence_id=observation.sequence_id,
            queue_depth=len(self.mcur_store.load_frames()),
        )

    def _load_mst_records(self) -> list[MemoryRecord]:
        events = self.mst_store.load_events()
        records: list[MemoryRecord] = []
        for idx, evt in enumerate(events):
            text = str(evt.get("refined_caption") or evt.get("caption") or evt.get("transcript") or "").strip()
            if not text:
                continue
            keyframes = evt.get("keyframes") or []
            frame_ref = str(keyframes[0].get("path") or "") if keyframes and isinstance(keyframes[0], dict) else ""
            records.append(
                MemoryRecord(
                    memory_id=str(evt.get("event_id") or f"mst_{idx}"),
                    session_id=self.session_id,
                    tier="M_st",
                    content=text,
                    timestamp_ns=int(float(evt.get("end_time", 0.0) or 0.0) * 1e9) or time.time_ns(),
                    stream_id="camera/ego" if frame_ref else "text/user",
                    payload_ref=frame_ref,
                    version=int(evt.get("version", 1) or 1),
                    editable=True,
                    metadata={
                        "start_time": evt.get("start_time"),
                        "end_time": evt.get("end_time"),
                        "status": evt.get("status"),
                        "transcript": evt.get("transcript", ""),
                    },
                )
            )
        records.reverse()
        return records

    def _load_mlt_records(self) -> list[MemoryRecord]:
        try:
            from online_memory_view.service import load_session_long_term_memory

            view = load_session_long_term_memory(self.session_dir.parent, self.session_id)
        except Exception:
            return []
        if not isinstance(view, dict):
            return []
        records: list[MemoryRecord] = []
        episodic = view.get("episodic") or {}
        for scale in ("30sec", "3min", "10min", "1h"):
            for item in episodic.get(scale) or []:
                content = str(item.get("content") or "").strip()
                if content:
                    records.append(
                        MemoryRecord(
                            memory_id=str(item.get("id") or f"mlt_{scale}"),
                            session_id=self.session_id,
                            tier=f"M_lt:{scale}",
                            content=content,
                            editable=(scale == "30sec"),
                            metadata={"scale": scale},
                        )
                    )
        return records

    def list_memories(self, *, tier: str | None = None, limit: int = 100) -> list[MemoryRecord]:
        all_records = self._load_mst_records() + self._load_mlt_records()
        if tier:
            all_records = [r for r in all_records if r.tier == tier or r.tier.startswith(tier)]
        return all_records[:limit]

    def search_memories(self, query: str, *, tier: str | None = None, limit: int = 8) -> list[MemoryRecord]:
        records = self.list_memories(tier=tier, limit=500)
        q_tokens = _tokenize(query)
        if not q_tokens:
            return records[:limit]
        scored: list[tuple[float, MemoryRecord]] = []
        for idx, rec in enumerate(records):
            overlap = len(q_tokens & _tokenize(rec.content))
            score = (overlap / max(1, len(q_tokens))) + (0.05 / (1 + idx))
            scored.append((score, rec))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [rec for _, rec in scored[:limit]]

    def get_memory(self, memory_id: str) -> MemoryRecord | None:
        for rec in self.list_memories(limit=500):
            if rec.memory_id == memory_id:
                return rec
        return None

    def update_memory(self, memory_id: str, content: str, metadata: dict[str, Any] | None = None) -> MemoryRecord | None:
        events = self.mst_store.load_events()
        for evt in events:
            if str(evt.get("event_id")) == memory_id:
                updated = dict(evt)
                updated["caption"] = content
                updated["refined_caption"] = content
                updated["version"] = int(updated.get("version", 1) or 1) + 1
                self.mst_store.update_events([updated])
                return self.get_memory(memory_id)
        return None

    def delete_memory(self, memory_id: str) -> bool:
        events = self.mst_store.load_events()
        kept = [e for e in events if str(e.get("event_id")) != memory_id]
        if len(kept) == len(events):
            return False
        self.mst_store.save_events(kept)
        return True

    def _load_recent_mcur_images(self, limit: int = 4) -> list[tuple[bytes, str]]:
        frames = self.mcur_store.load_frames()[-limit:]
        result: list[tuple[bytes, str]] = []
        for item in frames:
            rel = str(item.get("path") or item.get("source_path") or "")
            if not rel:
                continue
            full = self.session_dir / rel
            if full.is_file():
                ext = full.suffix.lstrip(".").lower() or "jpeg"
                result.append((full.read_bytes(), ext))
        return result

    async def query(self, request: QueryRequest) -> QueryResponse:
        t0 = time.perf_counter()
        self._query_count += 1
        memories = self.search_memories(request.question, limit=request.max_evidence)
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
                    "text": (
                        f"EM²Mem Online Memory Context (M_cur / M_st / M_lt):\n{evidence_text}\n\n"
                        f"Question: {request.question}\n"
                        "Answer concisely grounded in the evidence above and respond in the same language as the question."
                    ),
                }
            ]
            for raw_bytes, enc in self._load_recent_mcur_images(limit=4):
                mime = "image/jpeg" if enc in {"jpg", "jpeg"} else f"image/{enc}"
                b64 = base64.b64encode(raw_bytes).decode("ascii")
                parts.append({"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}})
            try:
                answer = await self._call_openai_vlm(
                    [
                        {
                            "role": "system",
                            "content": "You are EM²Mem Online, an event-centric multimodal memory assistant.",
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
        # Persist turn into legacy EM2Mem QA history so /session/{id}/qa_history stays aligned
        try:
            append_qa_history(
                session_dir=self.session_dir,
                session_id=self.session_id,
                question=request.question,
                answer=answer,
                metadata={
                    "harness_id": "em2mem_online",
                    "model_used": self.model_id,
                    "latency_ms": round(latency_ms, 2),
                    "evidence_count": len(evidence),
                },
            )
        except Exception:
            pass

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
            metadata={"tiers": {"m_cur_frames": len(self.mcur_store.load_frames()), "m_st_events": len(self.mst_store.load_events())}},
        )

    def runtime_snapshot(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "harness_id": "em2mem_online",
            "running": self._running,
            "model_id": self.model_id,
            "session_dir": str(self.session_dir),
            "observations_received": self._obs_count,
            "queries_answered": self._query_count,
            "m_cur_frames": len(self.mcur_store.load_frames()),
            "m_st_events": len(self.mst_store.load_events()),
            "m_cur_state": self.mcur_store.get_state(),
        }
