"""Exercise the real registry, session lifecycle, WebSocket and HTTP paths with no GPU."""

import asyncio
import math

from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest
from starlette.websockets import WebSocketDisconnect

from api import register_platform_routers
from api.duplex import HEADER, unpack_media
from bootstrap import build_platform_container
from harnesses.prostream_duplex import factory
from harnesses.prostream_duplex.voice import DuplexVoice, split_phrase


class Engine:
    def __init__(self):
        self.live = set()
        self.blocks = {}

    async def acquire(self, sid):
        self.live.add(sid)
        return {}

    async def release(self, sid):
        self.live.remove(sid)

    def cancel(self, turn):
        if turn in self.blocks:
            self.blocks[turn].set()

    async def stream(self, sid, turn, *, text, lane, **request):
        assert sid in self.live
        if lane == "watch":
            yield dict(type="done", action="silence", metrics={})
            return
        yield dict(type="delta", text="new")
        if text == "long":
            gate = self.blocks[turn] = asyncio.Event()
            await asyncio.wait_for(gate.wait(), 2)
            yield dict(type="done", action="cancelled")
            return
        yield dict(type="done", action="answer", text="new", metrics={})


@pytest.fixture
def platform(tmp_path, monkeypatch):
    monkeypatch.setenv("LIGHTMEM_ENABLE_PROSTREAM", "1")
    monkeypatch.delenv("LIGHTMEM_PROSTREAM_VOICE", raising=False)
    monkeypatch.delenv("LIGHTMEM_PUBLIC_PLAYGROUND", raising=False)
    monkeypatch.setenv("LIGHTMEM_MEDIA_ROOT", str(tmp_path / "media"))
    engine = Engine()
    monkeypatch.setattr(factory, "LocalEngine", lambda: engine)
    app = FastAPI()
    container = app.state.platform = build_platform_container(db_path=tmp_path / "test.db")
    register_platform_routers(app)
    with TestClient(app) as client:
        yield client
    assert not engine.live
    container.close()


def take(ws, kind):
    for _ in range(20):
        item = ws.receive_json()
        if item.get("event_type", item.get("type")) == kind:
            return item.get("payload", item)
    pytest.fail(f"No {kind} event")


def test_private_duplex_turns_and_disconnect(platform, tmp_path):
    client = platform
    caps = client.get("/v2/capabilities").json()
    assert any(row["id"] == "prostream_duplex" for row in caps["harnesses"])
    assert any(row["full_duplex"] and row["provider"] == "prostream" for row in caps["models"])
    create = dict(harness_id="prostream_duplex", transport_id="duplex_ws")
    assert client.post("/v2/sessions", json=dict(create, model_id="mock-vlm")).status_code == 422
    sid = client.post("/v2/sessions", json=create).json()["session"]["session_id"]
    url = f"/v2/sessions/{sid}"
    with pytest.raises(WebSocketDisconnect), client.websocket_connect(
        url + "/duplex", headers={"origin": "http://another.invalid"}
    ):
        pass
    with client.websocket_connect(url + "/duplex") as ws:
        assert take(ws, "ready")["session_id"] == sid
        with pytest.raises(WebSocketDisconnect), client.websocket_connect(url + "/duplex"):
            pass
        ws.send_bytes(b"bad")
        take(ws, "control.error")
        ws.send_json({"type": "query", "text": "long"})
        delta = take(ws, "agent.response.delta")
        ws.send_bytes(HEADER.pack(1, 3, 0) + b"jpeg")
        assert take(ws, "ingest.ack")["accepted"]
        step = take(ws, "duplex.turn")
        assert step["lane"] == "watch" and step["muted"]
        ws.send_json({"type": "query", "text": "replace"})
        assert delta["turn"] in take(ws, "duplex.interrupt")["turns"]
        turn = take(ws, "duplex.turn")
        assert turn["turn"] != delta["turn"] and turn["text"] == "new"
        assert client.get(url + "/memories").json()["count"] == 1
        assert client.post(url + "/query", json={"question": "again"}).json()["answer"] == "new"
        ws.send_json({"type": "watch", "text": "watch", "reset": True})
        take(ws, "duplex.watch")
        assert client.get(url + "/memories").json()["count"] == 0
    assert not client.get(url).json()["session"]["active"]
    events = client.get(url + "/events").json()["events"]
    assert not any(
        row["event_type"] == "agent.response.delta" or row["payload"].get("action") == "silence"
        for row in events
    )
    assert not list((tmp_path / "media").rglob("*.jpeg"))


@pytest.mark.parametrize("public,enabled", [("1", "1"), ("0", "0")])
def test_duplex_is_opt_in_and_private(tmp_path, monkeypatch, public, enabled):
    monkeypatch.setenv("LIGHTMEM_ENABLE_PROSTREAM", enabled)
    monkeypatch.setenv("LIGHTMEM_PUBLIC_PLAYGROUND", public)
    monkeypatch.setenv("LIGHTMEM_MEDIA_ROOT", str(tmp_path / "media"))
    container = build_platform_container(db_path=tmp_path / "platform.db")
    try:
        assert not container.harness_registry.has("prostream_duplex")
        assert not container.model_registry.get("prostream-v4.3-step564")
        assert not container.source_registry.get_transport("duplex_ws")
    finally:
        container.close()


@pytest.mark.parametrize("kind,t", [(1, math.nan), (1, math.inf), (2, -1), (6, 0)])
def test_bad_media_time_or_type(kind, t):
    with pytest.raises(ValueError):
        unpack_media("test", HEADER.pack(kind, 7, t) + b"abc")


@pytest.mark.asyncio
async def test_interrupt_invalidates_running_and_queued_audio():
    emitted = asyncio.Queue()
    started = asyncio.Event()
    gate = asyncio.Event()
    loop = asyncio.get_running_loop()

    class Fake:
        async def emit(self, kind, **data):
            emitted.put_nowait((kind, data["turn"]))

        def speak(self, text):
            loop.call_soon_threadsafe(started.set)
            asyncio.run_coroutine_threadsafe(gate.wait(), loop).result(2)
            return b"aa", 16000

    voice = DuplexVoice(Fake(), None)
    voice.models = Fake()
    voice.enable(True)
    voice.tasks = [asyncio.create_task(voice._synthesize())]
    try:
        voice.delta("old", "第一段文字。")
        voice.delta("old", "下一段文字。")
        await asyncio.wait_for(started.wait(), 1)
        voice.interrupt()
        gate.set()
        voice.delta("new", "听到了。")
        voice.finish("new", True)
        assert await asyncio.wait_for(emitted.get(), 1) == ("duplex.audio", "new")
        assert emitted.empty()
        assert split_phrase("The eggs are in a", True)[0] == "The eggs are in"
    finally:
        gate.set()
        await voice.stop()


@pytest.mark.asyncio
async def test_tts_preview_is_private_and_reused_only_for_matching_text():
    emitted = asyncio.Queue()
    calls = []

    class Fake:
        async def emit(self, kind, **data):
            emitted.put_nowait((kind, data))

        def speak(self, text):
            calls.append(text)
            return text.encode(), 16000

    voice = DuplexVoice(Fake(), None)
    voice.models = Fake()
    voice.enable(True)
    voice.tasks = [asyncio.create_task(voice._synthesize())]
    try:
        voice.preview("正在")
        voice.delta("confirmed", "开始")
        voice.finish("confirmed", True)
        name, first = await asyncio.wait_for(emitted.get(), 1)
        assert name == "duplex.audio" and first["turn"] == "confirmed" and not first["cached"]
        voice.delta("next", "正在")
        voice.finish("next", True)
        _, second = await asyncio.wait_for(emitted.get(), 1)
        assert second["turn"] == "next" and second["cached"]
        # Reusing synthesized bytes must never remove a model announcement.
        voice.delta("again", "正在")
        voice.finish("again", True)
        _, repeated = await asyncio.wait_for(emitted.get(), 1)
        assert repeated["turn"] == "again" and repeated["pcm"] == second["pcm"]
        assert emitted.empty() and calls == ["正在", "开始"]
        voice.clear_cache()
        assert not voice.prefixes
    finally:
        await voice.stop()
