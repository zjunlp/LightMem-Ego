"""End-to-end platform contract tests. No model, internet or secret required."""
import asyncio
import io
import json
from pathlib import Path
import sys
import wave

from fastapi.testclient import TestClient
import httpx
from PIL import Image
import pytest
from websockets.asyncio.server import serve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src/backend"))
from main import create_app
from harnesses.api_stream import ApiStreamHarness, WindowedChat
from contracts.harness import QueryRequest
from contracts.errors import HarnessError
from ingress.normalization import normalize_observation_payload as observation


def jpg():
    buf = io.BytesIO()
    Image.new("RGB", (64, 48), "green").save(buf, format="JPEG")
    return buf.getvalue()


def wav():
    buf = io.BytesIO()
    with wave.open(buf, "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(bytes(32000))
    return buf.getvalue()


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("LIGHTMEM_MEDIA_ROOT", str(tmp_path / "online_sessions"))
    monkeypatch.setenv("OPENAI_BASE_URL", "https://model.example/v1")
    monkeypatch.setenv("LIGHTMEM_ENABLE_CHAT_API", "1")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    app = create_app(include_legacy=False, db_path=tmp_path / "db")
    with TestClient(app) as test_client:
        yield test_client
    app.state.platform.close()


def test_windowed_api_stream(client, monkeypatch, tmp_path):
    from harnesses.api_stream import openai
    calls = []

    def endpoint(request):
        assert request.headers["authorization"] == "Bearer test-session-secret"
        assert str(request.url) == "https://model.example/v1/chat/completions"
        calls.append(json.loads(request.content))
        return httpx.Response(200, text='data: {"choices":[{"delta":{"content":"Blue"}}]}\n\n'
                                        'data: {"choices":[{"delta":{"content":" box"}}]}\n\ndata: [DONE]\n\n')

    factory = httpx.AsyncClient
    monkeypatch.setattr(openai.httpx, "AsyncClient",
                        lambda **kwargs: factory(transport=httpx.MockTransport(endpoint), **kwargs))
    body = {"harness_id": "api_chat", "model_id": "gpt-4o-mini", "api_key": "test-session-secret"}
    created = client.post("/v2/sessions", json=body).json()["session"]
    assert created["capabilities"]["metadata"]["native_streaming"] is False
    url = "/v2/sessions/" + created["session_id"]
    assert client.post(url + "/audio", files={"audio": ("clip.wav", wav())}).status_code == 422
    assert client.get(url + "/memories").status_code == 501
    assert client.get(url + "/tasks").status_code == 501
    for i in range(12):
        assert client.post(url + "/text", json={"text": f"text-{i}", "sequence_id": i}).is_success
    assert client.post(url + "/frames", files={"frame": ("sample.jpeg", jpg())}).is_success
    assert not calls and not list((tmp_path / "online_sessions").iterdir())
    with client.websocket_connect(url + "/ws") as ws:
        ws.send_json({"type": "query", "question": "Where?"})
        parts = []
        for _ in range(8):
            event = ws.receive_json()
            if event.get("event_type") == "agent.response.delta":
                parts.append(event["payload"]["text"])
            if event.get("event_type") == "agent.response":
                assert event["payload"]["answer"] == "Blue box"
                break
        assert parts == ["Blue", " box"]
    assert len(calls) == 1 and calls[0]["stream"]
    content = calls[0]["messages"][-1]["content"]
    assert len(content) == 9 and content[0]["text"] == "text-5"
    assert content[-2]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert client.post(url + "/stop").is_success
    events = client.get(url + "/events").json()["events"]
    assert [e["event_type"] for e in events] == ["stream.status", "agent.response", "stream.status"]
    assert events[-1]["payload"]["status"] == "stopped"
    assert b"test-session-secret" not in (tmp_path / "db").read_bytes()
    assert client.post(url + "/text", json={"text": "late"}).status_code == 404


def test_incompatible_and_unsafe_settings_rejected(client, monkeypatch):
    for config in [
        {"harness_id": "em2mem_online", "model_id": "gemini-3.1-flash-live-preview"},
        {"harness_id": "api_stream", "model_id": "mock-vlm"},
        {"profile_id": "direct_api"},
        {"profile_id": "direct_api", "api_key": "x", "runtime": {"memory": True}},
    ]:
        assert client.post("/v2/sessions", json=config).status_code == 422
    monkeypatch.setenv("OPENAI_API_KEY", "server-only")
    assert client.post("/v2/sessions", json={"profile_id": "direct_api",
                                            "base_url": "https://other.example"}).status_code == 422
    assert not client.get("/v2/sessions").json()["sessions"]


def test_native_live_connection_keeps_context():
    async def check():
        frames = []

        async def handler(socket):
            assert socket.request.headers["x-goog-api-key"] == "fake"
            setup = json.loads(await socket.recv())["setup"]
            assert setup["model"] == "models/live-test"
            assert setup["realtimeInputConfig"]["turnCoverage"] == "TURN_INCLUDES_ALL_INPUT"
            await socket.send('{"setupComplete":{}}')
            async for msg in socket:
                frame = json.loads(msg)["realtimeInput"]
                frames.append(frame)
                if "text" in frame:
                    await socket.send(b'{"serverContent":{"outputTranscription":{"text":"ok"}}}')
                    await socket.send('{"serverContent":{"turnComplete":true}}')

        async with serve(handler, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            harness = ApiStreamHarness(dict(model_id="live-test", model_provider="gemini_live", api_key="fake",
                                           base_url=f"ws://127.0.0.1:{port}", session_id="live",
                                           modalities=("image", "text", "audio")))
            await harness.start()
            try:
                for i, (kind, data, enc) in enumerate([("image", jpg(), "jpg"), ("audio", wav(), "wav")]):
                    obs = observation(session_id="live", modality=kind, payload_bytes=data, encoding=enc, sequence_id=i)
                    assert (await harness.ingest(obs)).accepted
                for question in ("one", "two"):
                    result = await harness.query(QueryRequest(question, "live"))
                    assert result.answer == "ok" and result.metadata["native_streaming"]
                assert [next(iter(f)) for f in frames] == [
                    "video", "audio", "text", "text"]
                assert frames[1]["audio"]["mimeType"] == "audio/pcm;rate=16000"
            finally:
                await harness.stop()
    asyncio.run(check())


def test_em2mem_real_stream_pipeline(client, monkeypatch, tmp_path):
    monkeypatch.setenv("EM2MEM_FRAME_STREAM_ENQUEUE_REFINE", "0")
    monkeypatch.setenv("EM2MEM_AUDIO_ASR_ENABLED", "1")
    r = client.post("/v2/sessions", json={"harness_id": "em2mem_online", "model_id": "mock-vlm"})
    sid = r.json()["session"]["session_id"]
    folder = tmp_path / "online_sessions" / sid
    url = "/v2/sessions/" + sid
    for i in range(3):
        res = client.post(url + "/frames", files={"frame": ("a.jpg", jpg())},
                          data={"sequence_id": i, "source_timestamp_ns": (i + 1) * 10**9})
        assert res.is_success, res.text
    assert client.post(url + "/frames", files={"frame": ("a.jpg", jpg())}, data={"sequence_id": 1}).status_code == 409
    assert client.post(url + "/audio", files={"audio": ("a.wav", wav())},
                       data={"duration_ns": 10**9, "sequence_id": 0}).is_success
    assert (folder / "stream" / "frame_event_state.json").exists()
    assert not (folder / "frames").exists()
    assert len(client.get(url + "/memories?tier=M_cur").json()["memories"]) >= 2
    assert not client.get(url + "/memories?tier=M_st").json()["memories"]
    assert client.post(url + "/stop").is_success
    state = json.loads((folder / "stream/stream_state.json").read_text())
    assert state["status"] == "ending" and state["stream_end_task_id"]
    assert len((folder / "short_term/micro_events.jsonl").read_text().splitlines()) == 1


def test_route_uses_query_engine_and_scoped_credentials(client, monkeypatch):
    from harnesses.em2mem_online.model_context import query_model
    import harnesses.em2mem_online.query as online_query

    def fake_query(**args):
        assert query_model.get().api_key == "request-only"
        assert args["question"] == "What?" and args["final_evidence_k"] == 2
        return {"status": "ok", "answer": "Here", "retrieval_mode": "mixed",
                "raw": {"selected_evidence": [{"text": "abc"}]}}
    monkeypatch.setattr(online_query, "query_session", fake_query)
    sid = client.post("/v2/sessions", json={"profile_id": "ego_memory", "api_key": "request-only"}).json()["session"]["session_id"]
    url = f"/v2/sessions/{sid}"
    response = client.post(url + "/query", json={"question": "What?", "max_evidence": 2})
    assert response.json()["evidence"] == [{"text": "abc"}]
    assert response.json()["metadata"]["retrieval_mode"] == "mixed"
    assert not query_model.get()


def test_real_long_term_view_and_archive_consistency(client, tmp_path):
    sid = client.post("/v2/sessions", json={"harness_id": "em2mem_online", "model_id": "mock-vlm"}).json()["session"]["session_id"]
    url = "/v2/sessions/" + sid
    folder = tmp_path / "online_sessions" / sid
    root = folder / "em2mem"
    (root / "captions").mkdir(parents=True)
    (root / "memory_config.json").write_text(json.dumps({
        "status": "memory_ready", "memory_version": 2, "caption_root": "em2mem/captions"}))
    (root / "captions" / f"{sid}_30sec.json").write_text(json.dumps([
        {"doc_id": "example", "start_time": 0, "end_time": 30, "fine_caption": "Green box."}]))
    res = client.get(url + "/memories?tier=M_lt").json()["memories"]
    assert res[0]["content"] == "Green box." and res[0]["version"] == 2
    assert client.post(url + "/text", json={"text": "blue box"}).is_success
    mid = client.get(url + "/memories?tier=M_st").json()["memories"][0]["memory_id"]
    endpoint = url + "/memories/" + mid
    assert client.put(endpoint, json={"content": "red box"}).is_success
    assert client.get(endpoint).json()["memory"]["content"] == "red box"
    assert client.delete(endpoint).is_success
    assert not client.get(url + "/memories?tier=M_cur").json()["memories"]
    assert mid not in (folder / "short_term/archive/micro_events_all.jsonl").read_text()


def test_stream_shutdown_cancels_pending_turn():
    async def check():
        harness = WindowedChat(dict(model_id="test", model_provider="openai_compatible", api_key="fake",
                                       base_url="https://model.example", session_id="test", modalities=("text",),
                                       max_images=1))
        started = asyncio.Event()

        async def wait_for_cancel(question):
            started.set()
            await asyncio.sleep(30)
            yield "late reply"

        harness.provider.answer = wait_for_cancel
        await harness.start()
        pending = asyncio.create_task(harness.query(QueryRequest("question", "test")))
        await started.wait()
        ack = await harness.ingest(observation(session_id="test", modality="text", payload_text="late"))
        assert not ack.accepted and ack.status == "backpressure"
        await asyncio.wait_for(harness.stop(), 2)
        with pytest.raises(HarnessError):
            await pending
        assert harness.provider.client.is_closed

    asyncio.run(check())


def test_video_chunk_uses_existing_worker_queue(client, tmp_path):
    import shutil
    import subprocess

    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.skip("ffmpeg tools unavailable")
    clip = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=green:s=64x64:d=1",
                    "-c:v", "mpeg4", str(clip)], check=True)
    sid = client.post("/v2/sessions", json={"harness_id": "em2mem_online", "model_id": "mock-vlm",
                                            "transport_id": "video_chunks"}).json()["session"]["session_id"]
    url = f"/v2/sessions/{sid}"
    response = client.post(url + "/chunks", files={"video": ("clip.mp4", clip.read_bytes(), "video/mp4")})
    assert response.is_success, response.text
    assert list((tmp_path / "online_tasks/stream_chunk").glob(f"{sid}*.json"))


def test_current_image_reaches_model_alongside_text(client, monkeypatch):
    from harnesses.em2mem_online.query import query_engine

    prompts = []

    class Model:
        def generate(self, prompt):
            prompts.append(prompt)
            return "绿色"

    monkeypatch.setattr(query_engine, "_get_short_term_answer_model", Model)
    response = client.post("/v2/sessions", json={"profile_id": "ego_memory", "api_key": "test-only"})
    url = "/v2/sessions/" + response.json()["session"]["session_id"]
    assert client.post(url + "/frames", files={"frame": ("green.jpg", jpg())}).is_success
    assert client.post(url + "/text", json={"text": "I put the silver keys in the purple box."}).is_success
    response = client.post(url + "/query", json={"question": "What is the dominant color in the current image?"})
    assert response.is_success, response.text
    assert response.json()["metadata"]["sent_image_count"] == 1
    content = prompts[-1][-1]["content"]
    assert "purple box" in content[0]["text"]
    image = next(block["image"] for block in content if block["type"] == "image")
    with Image.open(image) as frame:
        red, green, blue = frame.getpixel((0, 0))
        assert green > max(red, blue)


def test_registered_model_bypasses_legacy_shared_response_cache(tmp_path):
    from em2mem.llm.openai_gpt import OpenAIModel, cache_response

    model = OpenAIModel("registered-model", session_scoped=True, api_key="test-only",
                        base_url="https://model.example/v1", cache_dir=str(tmp_path))
    assert model.model_name == "registered-model"
    calls = []

    @cache_response
    def generate(self, prompt):
        calls.append(prompt)
        return str(len(calls))

    assert generate(model, "same") == "1"
    assert generate(model, "same") == "2"
    assert not list(tmp_path.iterdir())


def test_platform_rename_after_stop_and_stale_update(client):
    response = client.post("/v2/sessions", json={"model_id": "mock-vlm", "title": "首场"})
    sid = response.json()["session"]["session_id"]
    url = f"/v2/sessions/{sid}"
    assert client.get(url + "/title").json()["title"] == "首场"
    assert client.post(url + "/stop").is_success
    payload = {"title": "  Session 二  ", "expected_revision": 0}
    saved = client.patch(url + "/title", json=payload)
    assert saved.is_success and saved.json()["title_revision"] == 1
    assert client.get(url).json()["session"]["title"] == "Session 二"
    stale = client.patch(url + "/title", json=payload)
    assert stale.status_code == 409
    assert stale.json()["error"]["details"]["current"] == saved.json()
    for invalid in [" ", "a\nb", "长" * 101]:
        assert client.patch(url + "/title", json={"expected_revision": 1, "title": invalid}).status_code == 422
