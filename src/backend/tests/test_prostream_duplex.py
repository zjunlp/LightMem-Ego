"""Deterministic CPU regressions for independent visual, speech and user turn lifetimes."""

import asyncio
import io

import pytest

from contracts.harness import Harness, QueryRequest
from contracts.memory import MemoryProvider
from contracts.source import Observation
from harnesses.prostream_duplex.adapter import ProStreamDuplex
from harnesses.prostream_duplex.engine import LocalEngine
from harnesses.prostream_duplex.memory import OnlineMemory
from harnesses.prostream_duplex.protocol import Capture, pack, read_message
from harnesses.prostream_duplex.voice import DuplexVoice
from harnesses.prostream_duplex.time_refs import time_targets


class PausedEngine:
    def __init__(self):
        self.live = set()
        self.work = {}
        self.requests = asyncio.Queue()

    async def acquire(self, sid):
        self.live.add(sid)
        return {}

    async def release(self, sid):
        self.live.remove(sid)

    def cancel(self, turn):
        if turn in self.work:
            self.work[turn].put_nowait(dict(type="done", action="cancelled"))

    async def stream(self, sid, turn, **request):
        assert sid in self.live
        queue = self.work[turn] = asyncio.Queue()
        try:
            self.requests.put_nowait((turn, request))
            while True:
                row = await queue.get()
                yield row
                if row["type"] == "done":
                    return
        finally:
            self.work.pop(turn)

    def complete(self, turn, action="answer", text="answer"):
        self.work[turn].put_nowait(dict(type="done", action=action, text=text, metrics={}))

    async def next(self):
        return await asyncio.wait_for(self.requests.get(), 1)


def obs(n, sid="one"):
    return Observation(sid, "camera", "ego", "image", n, n * 10**9, encoding="jpeg", payload_bytes=b"jpeg")


def harness(engine):
    return ProStreamDuplex(dict(session_id="one", runtime={"watch": "notify me"}), engine)


async def event(h, kind):
    async def receive():
        async for e in h.events():
            if e.event_type == kind:
                return e.payload

    return await asyncio.wait_for(receive(), 1)


@pytest.mark.asyncio
async def test_equal_model_announcements_remain_separate_decisions():
    engine = PausedEngine()
    h = harness(engine)
    text = "打开盖子。"
    raw = "</response>" + text + "<|im_end|>"
    ids = [151670, 10, 11, 12, 151645]
    await h.start()
    try:
        for seq in range(3):
            assert (await h.ingest(obs(seq))).accepted
            turn, request = await engine.next()
            assert request["text"] == "notify me"
            engine.work[turn].put_nowait(dict(type="delta", text=text))
            engine.work[turn].put_nowait(
                dict(type="done", action="answer", text=text, raw=raw, ids=ids, metrics={})
            )
            assert (await event(h, "agent.response.delta"))["text"] == text
            outcome = await event(h, "duplex.turn")
            assert (outcome["text"], outcome["raw"], outcome["ids"]) == (text, raw, ids)
            assert outcome["sequence"] == seq and not outcome["muted"]
        rows = await h.list_memories()
        assert [r.content for r in rows] == [text] * 3
        assert [r.metadata["seconds"] for r in rows] == [2, 1, 0]
    finally:
        await h.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "action,raw",
    [
        ("silence", "</silence><|im_end|>"),
        ("suppress", "</response><|im_end|>"),
        ("invalid_action", "</silence>unexpected text"),
        ("truncated_action", "</response>unfinished"),
    ],
)
async def test_non_answer_preserves_raw_decision_without_making_a_memory(action, raw):
    engine = PausedEngine()
    h = harness(engine)
    await h.start()
    try:
        await h.ingest(obs(5))
        turn, _ = await engine.next()
        engine.work[turn].put_nowait(dict(type="done", action=action, raw=raw, ids=[31, 42], metrics={}))
        outcome = await event(h, "duplex.turn")
        assert (outcome["action"], outcome["text"], outcome["raw"], outcome["ids"]) == (
            action,
            "",
            raw,
            [31, 42],
        )
        assert not await h.list_memories()
    finally:
        await h.stop()


@pytest.mark.asyncio
async def test_full_duplex_during_answer_and_barge_in():
    engine = PausedEngine()
    h = harness(engine)
    assert isinstance(h, Harness) and isinstance(h, MemoryProvider)
    await h.start()
    try:
        first = asyncio.create_task(h.query(QueryRequest("where?", "one")))
        q, _ = await engine.next()
        engine.work[q].put_nowait({"type": "delta", "text": "The"})
        assert (await event(h, "agent.response.delta"))["text"] == "The"
        assert (await h.ingest(obs(0))).accepted
        tick, request = await engine.next()
        assert request["lane"] == "watch" and q in engine.work
        engine.complete(tick, text="blue book")
        assert (await event(h, "duplex.turn"))["muted"]
        replacement = await h.ask("what did you see earlier?")
        assert (await first).decision == "INTERRUPTED"
        q2, request = await engine.next()
        assert request["notes"] == [[0, "blue book"]]
        engine.complete(q2, text="a book")
        assert (await replacement).answer == "a book"
        assert [r.content for r in await h.list_memories()] == ["a book", "blue book"]
        assert q not in engine.work
    finally:
        await h.stop()
    assert not engine.live and not engine.work


@pytest.mark.asyncio
async def test_latest_frame_backpressure_and_reset():
    engine = PausedEngine()
    h = harness(engine)
    await h.start()
    try:
        assert (await h.ingest(obs(0))).accepted
        tick, _ = await engine.next()
        assert not (await h.ingest(obs(1, "another"))).accepted
        assert (await h.ingest(obs(1))).status == "accepted"
        assert (await h.ingest(obs(2))).status == "coalesced"
        assert not (await h.ingest(obs(2))).accepted
        engine.complete(tick, "suppress")
        latest, req = await engine.next()
        assert req["t"] == 2 and h.runtime_snapshot()["coalesced"] == 1
        engine.complete(latest, "silence")
        await event(h, "duplex.turn")
        await event(h, "duplex.turn")
        assert not await h.list_memories()
        await h.watch("new task", reset=True)
        assert (await h.ingest(obs(0))).accepted
        _, req = await engine.next()
        assert req["text"] == "new task" and req["generation"] == 1
    finally:
        await h.stop()
    assert not engine.work


def test_memory_bounded_causal_and_ordered():
    memory = OnlineMemory("one", max_bytes=6, limit=2)
    for i in range(7):
        memory.observe(Capture(i, b"xx"))
        memory.note("observation", f"第{i}次", i)
    frames, records = memory.history("第5秒之前做了什么", 5)
    assert all(f.t <= 5 for f in frames) and frames[0].role == "HISTORY"
    assert [r.content for r in records] == ["第5次"]
    assert memory.size == 6 and len(memory.entries) == 2
    frames, _ = memory.history("现在呢", 6)
    assert frames == [Capture(6, b"xx")]


def test_ipc_no_base64_and_short_read():
    images = [Capture(1.5, b"\x00\xff"), Capture(0, b"other", "HISTORY")]
    payload = pack({"op": "step", "text": "报告"}, images)
    assert payload.endswith(b"\x00\xffother")
    assert read_message(io.BytesIO(payload)) == ({"op": "step", "text": "报告"}, images)
    with pytest.raises(EOFError):
        read_message(io.BytesIO(payload[:-1]))


@pytest.mark.asyncio
async def test_unavailable_time_never_guessed_or_stored():
    engine = PausedEngine()
    h = harness(engine)
    await h.start()
    try:
        reply = await h.query(QueryRequest("第 900 秒发生了什么？", "one"))
        assert reply.decision == "NO_EVIDENCE" and reply.evidence == []
        assert (await event(h, "duplex.turn"))["action"] == "no_evidence"
        assert engine.requests.empty() and not await h.list_memories()
    finally:
        await h.stop()


@pytest.mark.parametrize(
    "prompt,expected",
    [
        ("刚才五秒钟前在做什么", [65]),
        ("第六十七秒发生了什么", [67]),
        ("一分钟零五秒", [65]),
        ("第2分10秒和一百二十秒", [130, 120]),
        ("第六十七秒和第 70 秒", [67, 70]),
        ("WHAT HAPPENED FIVE SECONDS AGO", [65]),
        ("at one minute and five seconds", [65]),
        ("sixty-seven seconds and 01:08", [67, 68]),
        ("01:05 and 66.5 seconds", [65, 66.5]),
        ("2 seconds ago and 5 seconds ago", [68, 65]),
        ("第二个人手里有两个鸡蛋吗", []),
        ("Did everyone finish?", []),
    ],
)
def test_spoken_time_targets(prompt, expected):
    assert time_targets(prompt, 70) == expected


@pytest.mark.asyncio
async def test_spoken_timestamp_selects_evidence_without_rewriting_the_question():
    engine = PausedEngine()
    h = harness(engine)
    await h.start()
    try:
        await h.watch("")
        await h.ingest(obs(65))
        await h.ingest(obs(70))
        h.listening = True
        question = "第六十五秒画面里有什么"
        h.prepare_speech(question)
        q, request = await engine.next()
        assert request["text"] == question
        assert request["images"] == [Capture(65, b"jpeg", "HISTORY")]
        h.listening = False
        answer = await h.ask(question, from_speech=True)
        engine.complete(q, text="a cup")
        reply = await answer
        assert (
            reply.evidence
            == (await event(h, "duplex.turn"))["evidence"]
            == [{"seconds": 65, "role": "HISTORY"}]
        )
    finally:
        await h.stop()


def test_earlier_questions_exclude_later_events_and_support_followups():
    m = OnlineMemory("one")
    for t in [60, 66, 68, 72]:
        m.observe(Capture(t, b"data"))
        m.note("observation", str(t), t)
    m.anchor(Capture(65, b"late"))
    assert [f.t for f in m.frames] == [60, 65, 66, 68, 72]
    m.note("dialogue", "a blue cup", 72, question="What is it?")
    for text in ("第67秒发生了什么", "01:07", "five words, 5 seconds ago"):
        frames, records = m.history(text, 72)
        assert [f.t for f in frames] == [66]
        assert [r.content for r in records] == ["66"]
    assert m.history("第90秒发生了什么", 72) == ([], [])
    assert m.history("What colour was it?", 72)[1][-1].tier == "dialogue"
    frames, notes = m.history("第66秒和第72秒分别看到了什么", 72)
    assert [f.t for f in frames] == [66, 72]
    assert not notes


@pytest.mark.asyncio
async def test_tentative_answer_only_published_after_confirmation():
    engine = PausedEngine()
    h = harness(engine)
    await h.start()
    try:
        await event(h, "stream.status")
        h.listening = True
        h.prepare_speech("what happened?")
        q, _ = await engine.next()
        engine.work[q].put_nowait(dict(type="delta", text="a cup"))
        engine.complete(q, text="a cup")
        await asyncio.sleep(0)
        assert not await h.list_memories()
        assert h.events_out._events.empty()
        h.listening = False
        reply = await h.ask("what happened?", from_speech=True)
        assert (await reply).answer == "a cup"
        assert (await event(h, "duplex.question"))["turn"] == q
        assert (await event(h, "agent.response.delta"))["text"] == "a cup"
        assert (await event(h, "duplex.turn"))["metrics"]["prepared_ms"] is not None
        assert engine.requests.empty()
    finally:
        await h.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "pieces,lead",
    [
        (["正", "在", "煎蛋。"], "正在"),
        (["A", " hand", " is", " pouring", " eggs."], "A hand is"),
    ],
)
async def test_speech_draft_warms_one_phrase_privately_then_publishes_original_tokens(pieces, lead):
    engine = PausedEngine()
    h = harness(engine)
    await h.start()
    try:
        h.voice = DuplexVoice(h, None)
        h.voice.enable(True)
        await event(h, "stream.status")
        h.listening = True
        h.prepare_speech("What's happening?")
        q, _ = await engine.next()
        for piece in pieces:
            engine.work[q].put_nowait(dict(type="delta", text=piece))
        engine.complete(q, text="".join(pieces))
        _, owner, prefix, first, _ = await asyncio.wait_for(h.voice.output.get(), 1)
        assert owner is None and first and prefix == lead
        assert h.voice.output.empty() and h.events_out._events.empty()
        assert not await h.list_memories()
        h.listening = False
        reply = await h.ask("What's happening?", from_speech=True)
        assert (await reply).answer == "".join(pieces)
        assert (await event(h, "duplex.question"))["turn"] == q
        assert [(await event(h, "agent.response.delta"))["text"] for _ in pieces] == pieces
        _, owner, prefix, first, _ = h.voice.output.get_nowait()
        assert owner == q and first and prefix == lead
    finally:
        await h.stop()


@pytest.mark.asyncio
@pytest.mark.parametrize("change", ["speech", "frame", "reset", "continued"])
async def test_tentative_answer_discarded_if_evidence_or_transcript_changes(change):
    engine = PausedEngine()
    h = harness(engine)
    await h.start()
    try:
        await h.watch("")
        await event(h, "duplex.watch")
        h.listening = True
        question = "What do you see?"
        h.prepare_speech(question)
        q, _ = await engine.next()
        engine.work[q].put_nowait(dict(type="delta", text="wrong"))
        engine.complete(q, text="wrong")
        await asyncio.sleep(0)
        if change == "speech":
            question = "What do you see in the distance?"
        elif change == "frame":
            await h.ingest(obs(2))
        elif change == "continued":
            h.discard_tentative()
        else:
            await h.watch("", reset=True)
        h.listening = False
        response = await h.ask(question, from_speech=True)
        new, req = await engine.next()
        assert q != new and req["text"] == question
        engine.complete(new, text="a cat")
        assert (await response).answer == "a cat"
        assert q not in engine.work
        assert [m.content for m in await h.list_memories()] == ["a cat"]
        while not h.events_out._events.empty():
            assert h.events_out._events.get_nowait().payload.get("turn") != q
    finally:
        await h.stop()


@pytest.mark.asyncio
async def test_interrupt_keeps_background_observer_without_speaking():
    engine = PausedEngine()
    h = harness(engine)
    await h.start()
    try:
        await h.ingest(obs(0))
        w, _ = await engine.next()
        h.listening = True
        await h.interrupt("speech")
        assert not (await event(h, "duplex.interrupt"))["turns"]
        engine.work[w].put_nowait(dict(type="delta", text="changed"))
        engine.complete(w, text="changed")
        first = await asyncio.wait_for(anext(h.events()), 1)
        assert first.event_type == "duplex.turn" and first.payload["muted"]
        assert first.payload["text"] == ""
        assert (await h.list_memories())[0].content == "changed"
    finally:
        await h.stop()


@pytest.mark.asyncio
async def test_cancelled_cold_start_does_not_reserve_a_slot(monkeypatch):
    engine = LocalEngine(max_sessions=1)
    loading = asyncio.Event()

    async def launch():
        engine.pump = asyncio.create_task(asyncio.Event().wait())
        loading.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(engine, "_launch", launch)
    begin = asyncio.create_task(engine.acquire("one"))
    await asyncio.wait_for(loading.wait(), 1)
    pump = engine.pump
    begin.cancel()
    with pytest.raises(asyncio.CancelledError):
        await begin
    assert pump.cancelled() and not engine.sessions and engine.pump is None


@pytest.mark.asyncio
async def test_two_sessions_share_worker_not_pending_queues(monkeypatch):
    import socket
    from harnesses.prostream_duplex.worker import serve
    from contracts.errors import HarnessError

    engine = LocalEngine(max_sessions=2)
    parent, child = socket.socketpair()
    dropped = asyncio.Queue()
    loop = asyncio.get_running_loop()

    class Worker:
        def step(self, row, images):
            assert images[0].data == row["sid"].encode()
            yield {"type": "delta", "text": row["text"]}
            yield {"type": "done", "action": "answer", "text": row["sid"]}

        def drop(self, sid):
            loop.call_soon_threadsafe(dropped.put_nowait, sid)

    async def launch():
        reader, engine.writer = await asyncio.open_connection(sock=parent)
        engine.pump = asyncio.create_task(engine._receive(reader))

    async def ask(sid, turn):
        return [
            r
            async for r in engine.stream(
                sid, turn, lane="query", text=turn, images=[Capture(1, sid.encode())]
            )
        ]

    monkeypatch.setattr(engine, "_launch", launch)
    server = asyncio.create_task(asyncio.to_thread(serve, child, Worker()))
    try:
        await engine.acquire("alice")
        first = engine.pump
        await engine.acquire("bob")
        assert first is engine.pump
        with pytest.raises(HarnessError, match="busy"):
            await engine.acquire("three")
        a, b = await asyncio.wait_for(asyncio.gather(ask("alice", "one"), ask("bob", "two")), 3)
        assert [e["text"] for e in a + b] == ["one", "alice", "two", "bob"]
        await engine.release("alice")
        assert await asyncio.wait_for(dropped.get(), 1) == "alice"
        assert (await ask("bob", "still online"))[-1]["text"] == "bob"
    finally:
        for sid in list(engine.sessions):
            await engine.release(sid)
        await asyncio.wait_for(server, 2)
        child.close()
    assert not engine.pending and not engine.pump
