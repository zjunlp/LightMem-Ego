"""Platform adapter. No inference, speech decoding or disk writes on the ingress loop."""

import asyncio
from contextlib import aclosing
from dataclasses import dataclass, field
from time import monotonic, perf_counter
from uuid import uuid4

from contracts.capabilities import HarnessCapabilities
from contracts.errors import HarnessError
from contracts.harness import IngestResult, QueryResponse
from harnesses.events import RuntimeEvents
from .memory import OnlineMemory
from .protocol import Capture
from .time_refs import time_targets

MODEL = "prostream-v4.3-step564"
HARNESS = "prostream_duplex"
DEFAULT_WATCH = "每当画面中开始一个新动作时，用一句中文告诉我正在做什么。"


def capabilities(voice=False):
    return HarnessCapabilities(
        id=HARNESS,
        name="ProStream Duplex",
        version="0.1.0",
        description="Local causal vision, proactive speech and interruptible questions.",
        modalities=("image", "text", "audio") if voice else ("image", "text"),
        supported_transports=("duplex_ws", "http_frame_audio", "text_events"),
        default_model=MODEL,
        supports_proactive=True,
        supports_memory_read=True,
        metadata=dict(
            native_streaming=True,
            full_duplex=True,
            providers=["prostream"],
            model_ids=[MODEL],
            default_source="file",
            local_audio=voice,
        ),
    )


def check_text(value):
    text = value.strip() if isinstance(value, str) else ""
    if not 0 < len(text) <= 2048 or any(token in text for token in ("<|", "</silence>", "</response>")):
        raise HarnessError("Send 1–2048 characters without control tokens.", 422)
    return text


@dataclass
class Turn:
    lane: str
    started: float
    sequence: int
    id: str = field(default_factory=lambda: uuid4().hex)
    interrupted: bool = False
    muted: bool = False
    first_ms: float | None = None
    confirm: asyncio.Event | None = None
    prepared_ms: float | None = None

    def elapsed(self):
        return round((perf_counter() - self.started) * 1000, 2)


@dataclass
class TentativeQuestion:
    question: str
    frame: Capture | None
    records: list
    turn: Turn
    task: asyncio.Task


class ProStreamDuplex:
    persist_ingress_media = False

    def __init__(self, config, engine, voice_factory=None):
        self.sid = config["session_id"]
        self.engine = engine
        self.events_out = RuntimeEvents(self.sid, HARNESS)
        self.memory = OnlineMemory(self.sid)
        self.voice = voice_factory(self) if voice_factory else None
        runtime = config.get("runtime", {})
        self.instruction = (
            check_text(runtime.get("watch", DEFAULT_WATCH)) if runtime.get("proactive", True) else ""
        )
        self.generation = 0
        self.running = self.listening = False
        self.current = {}
        self.tentative = None
        self.pending = None
        self.ready = asyncio.Event()
        self.tasks = set()
        self.received = self.replaced = self.decisions = 0
        self.last_time = None
        self.clock_start = None
        self.last_step = {}
        self.socket_active = False
        self.last_activity = monotonic()

    def capabilities(self):
        return capabilities(bool(self.voice))

    def events(self):
        return self.events_out.events()

    async def emit(self, kind, **payload):
        transient = kind in {"duplex.audio", "duplex.transcript", "duplex.speech"} or (
            kind == "duplex.turn" and payload.get("lane") == "watch" and not payload.get("text")
        )
        await self.events_out.emit(kind, transient=transient, **payload)

    def _spawn(self, coro):
        task = asyncio.create_task(coro)
        self.tasks.add(task)
        task.add_done_callback(self.tasks.discard)
        return task

    async def start(self):
        if self.running:
            return
        # CPU speech initialization and GPU checkpoint loading are independent.
        load = asyncio.create_task(self.engine.acquire(self.sid))
        try:
            if self.voice:
                await self.voice.start()
            info = await load
            self.running = True
            self.last_activity = monotonic()
            self._spawn(self._observe())
            await self.emit("stream.status", status="ready", model=MODEL, **info.get("metrics", {}))
        except BaseException:
            load.cancel()
            await asyncio.gather(load, return_exceptions=True)
            if self.voice:
                await self.voice.stop()
            await self.engine.release(self.sid)
            raise

    async def stop(self):
        if not self.running:
            return
        self.running = False
        self._invalidate()
        self.pending = None
        for task in list(self.tasks):
            task.cancel()
        try:
            await asyncio.gather(*self.tasks, return_exceptions=True)
            if self.voice:
                await self.voice.stop()
        finally:
            await self.engine.release(self.sid)
            self.memory.clear()
            await self.events_out.finish()

    def _invalidate(self, *, keep_watching=False):
        self.discard_tentative()
        if self.voice:
            self.voice.interrupt()
        ids = []
        for turn in self.current.values():
            if turn.interrupted:
                continue
            # A hidden observation is still useful for online memory. Let it
            # finish unless the input, instruction or session itself changed.
            if keep_watching and turn.lane == "watch" and turn.first_ms is None:
                turn.muted = True
                continue
            ids.append(turn.id)
            turn.interrupted = True
            self.engine.cancel(turn.id)
        return ids

    async def interrupt(self, reason="user"):
        ids = self._invalidate(keep_watching=reason != "watch")
        if self.voice and reason in {"user", "watch", "question"}:
            self.voice.reset_input()
        await self.emit("duplex.interrupt", reason=reason, turns=ids)

    async def watch(self, instruction, *, reset=False):
        text = check_text(instruction) if instruction else ""
        self.generation += 1
        self.instruction = text
        self.pending = None
        if reset:
            self.last_time = self.clock_start = None
            self.memory.clear()
            if self.voice:
                self.voice.clear_cache()
        await self.interrupt("watch")
        await self.emit("duplex.watch", instruction=text, generation=self.generation)

    async def ingest(self, observation):
        self.last_activity = monotonic()
        obs = observation

        def ack(status="accepted", reason=""):
            return IngestResult(
                status in ("accepted", "coalesced"),
                status,
                self.sid,
                obs.stream_id,
                obs.sequence_id,
                int(self.pending is not None),
                reason,
            )

        if not self.running or obs.session_id != self.sid:
            return ack("rejected_closed")
        if obs.modality == "image" and obs.payload_bytes:
            if obs.encoding.lower() not in {"jpg", "jpeg", "png", "webp"}:
                return ack("rejected_invalid", "Use JPEG, PNG or WebP.")
            if self.clock_start is None:
                self.clock_start = obs.source_timestamp_ns if obs.source_timestamp_ns > 10**16 else 0
            t = (obs.source_timestamp_ns - self.clock_start) / 1e9
            if t < 0 or (self.last_time is not None and t <= self.last_time):
                return ack("rejected_invalid", "Non-increasing frame timestamp. Reset before seeking.")
            self.last_time = t
            self.received += 1
            frame = Capture(t, obs.payload_bytes)
            self.memory.observe(frame)
            if not self.instruction or obs.metadata.get("snapshot") is True:
                return ack()
            replaced = self.pending is not None
            self.replaced += int(replaced)
            self.pending = frame, obs.sequence_id, perf_counter(), self.listening or "query" in self.current
            self.ready.set()
            return ack("coalesced" if replaced else "accepted")
        if obs.modality == "audio" and self.voice:
            if (
                obs.metadata.get("sample_rate", 16000) != 16000
                or obs.metadata.get("channels", 1) != 1
                or obs.encoding != "pcm"
                or not obs.payload_bytes
                or len(obs.payload_bytes) % 2
                or len(obs.payload_bytes) > 8192
            ):
                return ack("rejected_invalid", "Expected <=4096 PCM16 samples at 16 kHz.")
            return ack() if self.voice.push(obs.payload_bytes) else ack("backpressure")
        if obs.modality == "text":
            try:
                text = check_text(obs.payload_text)
                if obs.metadata.get("action") == "watch":
                    await self.watch(text)
                else:
                    await self.ask(text, obs.sequence_id)
                return ack()
            except HarnessError as exc:
                return ack("rejected_invalid", str(exc))
        return ack("rejected_invalid", "Unsupported input")

    async def _observe(self):
        while self.running:
            await self.ready.wait()
            self.ready.clear()
            if not self.pending:
                continue
            frame, seq, started, muted = self.pending
            self.pending = None
            turn = Turn("watch", started, seq, muted=muted or self.listening or "query" in self.current)
            self.current["watch"] = turn
            # The model retains the task and previous actual assistant tokens in its own KV.
            recent = self.memory.list("observation", 4)
            try:
                await self._run(turn, [frame], self.instruction, recent, frame.t)
            except Exception:
                if self.voice:
                    self.voice.finish(turn.id, valid=False)
                await self.emit(
                    "duplex.error", turn=turn.id, message="Visual turn failed. Check the local worker."
                )
            finally:
                self.current.pop("watch", None)

    def discard_tentative(self):
        candidate, self.tentative = self.tentative, None
        if candidate:
            candidate.turn.interrupted = True
            candidate.task.cancel()

    def prepare_speech(self, text):
        """Use the VAD hangover to compute, never publish, a possible reply."""
        if not self.listening or not self.running or "query" in self.current or self.tentative:
            return
        try:
            question = check_text(text)
        except HarnessError:
            return
        t = self.last_time or 0
        frames, records = self.memory.history(question, t)
        turn = Turn("query", perf_counter(), 0, confirm=asyncio.Event())
        task = self._spawn(self._answer(turn, question, t, frames, records))
        self.tentative = TentativeQuestion(question, self.memory.latest, records, turn, task)

    async def ask(self, question, sequence=0, *, from_speech=False):
        self.last_activity = monotonic()
        if not self.running:
            raise HarnessError("Session closed.", 409)
        question = check_text(question)
        # VAD already interrupted the output. Resetting the input here could
        # throw away the next syllables that arrived during ASR finalization.
        if not from_speech:
            await self.interrupt("question")
        t = self.last_time or 0
        frames, records = self.memory.history(question, t)
        candidate = self.tentative
        if (
            candidate
            and from_speech
            and candidate.question == question
            and not candidate.task.done()
            and candidate.frame is self.memory.latest
            and candidate.records == records
        ):
            self.tentative = None
            turn = candidate.turn
            self.current["query"] = turn
            turn.prepared_ms = turn.elapsed()
            # Retain the real model start for UI latency. Counting only the
            # post-confirmation wait would display a misleading near-zero TTFT.
            await self.emit("duplex.question", turn=turn.id, text=question, seconds=t)
            turn.confirm.set()
            return candidate.task
        self.discard_tentative()
        turn = Turn("query", perf_counter(), sequence)
        self.current["query"] = turn
        await self.emit("duplex.question", turn=turn.id, text=question, seconds=t)
        return self._spawn(self._answer(turn, question, t, frames, records))

    async def _answer(self, turn, question, t, frames, records):
        try:
            if turn.interrupted:
                return self._cancelled(turn)
            if not frames and not records and time_targets(question, t):
                if turn.confirm:
                    await turn.confirm.wait()
                if turn.interrupted:
                    return self._cancelled(turn)
                message = (
                    "在线记忆中没有这个时间点的画面或记录。"
                    if any("\u3400" <= c <= "\u9fff" for c in question)
                    else "There is no image or observation for that time in live memory."
                )
                await self.emit(
                    "duplex.turn",
                    turn=turn.id,
                    lane=turn.lane,
                    seconds=t,
                    sequence=turn.sequence,
                    action="no_evidence",
                    text=message,
                    metrics={},
                )
                if self.voice and not turn.interrupted:
                    self.voice.delta(turn.id, message)
                    self.voice.finish(turn.id, valid=True)
                return QueryResponse(message, self.sid, decision="NO_EVIDENCE", latency_ms=turn.elapsed())
            reply = await self._run(turn, frames, question, records, t)
            if reply.answer:
                self.memory.note("dialogue", reply.answer, t, question=question)
            return reply
        except Exception:
            if turn.confirm is not None and not turn.confirm.is_set():
                # A failed draft is retried through the normal path at end of speech.
                return self._cancelled(turn)
            if self.voice:
                self.voice.finish(turn.id, valid=False)
            await self.emit("duplex.error", turn=turn.id, message="Question failed. Check the local worker.")
            return QueryResponse("", self.sid, decision="ERROR", model_used=MODEL)
        finally:
            if self.current.get("query") is turn:
                self.current.pop("query")

    async def query(self, request):
        if request.session_id != self.sid:
            raise HarnessError("Session mismatch.", 409)
        task = await self.ask(request.question)
        reply = await task
        if reply.decision == "ERROR":
            raise HarnessError("ProStream inference failed.", 503)
        if not request.include_evidence:
            reply.evidence = []
        reply.evidence = reply.evidence[: max(0, request.max_evidence)]
        return reply

    def _cancelled(self, turn):
        return QueryResponse(
            "", self.sid, decision="INTERRUPTED", model_used=MODEL, latency_ms=turn.elapsed()
        )

    async def _confirmed(self, turn, events):
        """Hold speculative QA deltas behind the final transcript and evidence check."""
        held = []
        prefix = ""
        async for event in events:
            if turn.confirm is not None and not turn.confirm.is_set():
                if self.voice and event["type"] == "delta":
                    # The first token can be just one character or an article.
                    # Keep its original boundaries, and warm at most one phrase.
                    prefix += event["text"]
                    if not self.voice.preview(prefix) and len(held) < 7:
                        held.append(event)
                        continue
                await turn.confirm.wait()
            for earlier in held:
                yield earlier
            held.clear()
            yield event

    async def _run(self, turn, images, text, records, t):
        generation = self.generation
        notes = []
        for r in sorted(records, key=lambda r: r.metadata["seconds"]):
            content = r.content[:240]
            if r.tier == "dialogue":
                content = f'Q: {r.metadata["question"][:160]} A: {content}'
            notes.append([r.metadata["seconds"], content])
        request = dict(lane=turn.lane, t=t, text=text, generation=generation, notes=notes)
        common = dict(turn=turn.id, lane=turn.lane, seconds=t, sequence=turn.sequence)
        sent = perf_counter()
        async with aclosing(self.engine.stream(self.sid, turn.id, images=images, **request)) as stream:
            events = self._confirmed(turn, stream) if turn.confirm is not None else stream
            async for event in events:
                if turn.interrupted:
                    return self._cancelled(turn)
                kind = event["type"]
                if kind == "delta" and not turn.muted:
                    if turn.first_ms is None:
                        turn.first_ms = turn.elapsed()
                    await self.emit(
                        "agent.response.delta", **common, text=event["text"], first_ms=turn.first_ms
                    )
                    if self.voice and not turn.interrupted:
                        self.voice.delta(turn.id, event["text"])
                elif kind == "done":
                    break
            else:
                raise RuntimeError("Worker omitted terminal event")
        if turn.interrupted or event["action"] == "cancelled":
            return self._cancelled(turn)
        action = event["action"]
        visible = event.get("text", "") if action == "answer" else ""
        metrics = dict(
            event["metrics"],
            queue_ms=round((sent - turn.started) * 1000, 2),
            prepared_ms=turn.prepared_ms,
            first_ms=turn.first_ms,
            elapsed_ms=turn.elapsed(),
        )
        if turn.lane == "watch":
            self.decisions += 1
            self.last_step = metrics
            if visible:
                self.memory.note("observation", visible, t, sequence=turn.sequence)
                self.memory.anchor(images[-1])
        if self.voice and not turn.muted:
            self.voice.finish(turn.id, valid=bool(visible))
        # Preserve the actual decision even if a user is speaking or the
        # protocol was invalid. Only presentation and memory admission differ.
        evidence = [dict(seconds=f.t, role=f.role) for f in images]
        if turn.lane == "query":
            common["evidence"] = evidence
        await self.emit(
            "duplex.turn",
            **common,
            action=action,
            raw=event.get("raw"),
            ids=event.get("ids"),
            text=visible if not turn.muted else "",
            muted=turn.muted,
            metrics=metrics,
        )
        return QueryResponse(
            visible,
            self.sid,
            evidence,
            "RESPONSE" if visible else action.upper(),
            MODEL,
            metrics["elapsed_ms"],
            metrics,
        )

    def runtime_snapshot(self):
        return dict(
            running=self.running,
            model=MODEL,
            watch=self.instruction,
            speaking_user=self.listening,
            frames=self.received,
            coalesced=self.replaced,
            decisions=self.decisions,
            pending=int(bool(self.pending)),
            active_lanes=list(self.current),
            last_step=self.last_step,
            frame_bytes=self.memory.size,
            memories=len(self.memory.entries),
        )

    async def list_memories(self, *, tier=None, limit=100):
        return self.memory.list(tier, limit)

    async def search_memories(self, query, *, tier=None, limit=8):
        return self.memory.search(query, tier, limit)

    async def get_memory(self, memory_id):
        return next((e.record for e in self.memory.entries if e.record.memory_id == memory_id), None)

    async def update_memory(self, *args, **kwargs):
        raise HarnessError("Duplex observations are read-only.", 405)

    async def delete_memory(self, *args, **kwargs):
        raise HarnessError("Duplex observations are read-only.", 405)
