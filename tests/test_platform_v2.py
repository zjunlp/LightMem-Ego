from __future__ import annotations

import json
from pathlib import Path
import sys

from fastapi.testclient import TestClient
import jsonschema
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BACKEND_DIR = REPO_ROOT / "src" / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from main import create_app


@pytest.fixture()
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LIGHTMEM_MEDIA_ROOT", str(tmp_path / "online_sessions"))
    app = create_app(include_legacy=False, repo_root=REPO_ROOT, db_path=tmp_path / "test_platform.sqlite3")
    with TestClient(app) as tc:
        yield tc
    app.state.platform.close()


def test_em2mem_online_real_stores_and_legacy_interop(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify EM²Mem Online harness persists real M_cur/M_st/qa_history and interops with legacy routes."""
    import api.em2mem as api_server

    sessions_dir = tmp_path / "online_sessions"
    monkeypatch.setenv("LIGHTMEM_MEDIA_ROOT", str(sessions_dir))
    monkeypatch.setattr(api_server.common, "ONLINE_SESSIONS_DIR", sessions_dir)

    app = create_app(include_legacy=True, repo_root=REPO_ROOT, db_path=tmp_path / "interop.sqlite3")
    with TestClient(app) as tc:
        # Create EM²Mem Online session via v2 Harness API
        res = tc.post(
            "/v2/sessions",
            json={
                "harness_id": "em2mem_online",
                "model_id": "mock-vlm",
                "transport_id": "http_frame_audio",
                "runtime": {"proactive": False, "memory": True},
            },
        )
        assert res.status_code == 200
        sid = res.json()["session"]["session_id"]

        # Ingest both a frame and text via v2 Ingress Gateway
        assert tc.post(
            f"/v2/sessions/{sid}/frames",
            files={"frame": ("cam.jpg", b"\xff\xd8\xff\xd9", "image/jpeg")},
            data={"sequence_id": "1", "caption": "Desk with blue mug"},
        ).status_code == 200
        assert tc.post(
            f"/v2/sessions/{sid}/text",
            json={"text": "Placed passport inside the drawer.", "sequence_id": 2},
        ).status_code == 200

        # Query via v2 Interactions API
        qa = tc.post(f"/v2/sessions/{sid}/query", json={"question": "Where is the passport?"})
        assert qa.status_code == 200
        assert "passport" in qa.json()["answer"].lower()

        # Verify real EM²Mem on-disk artifacts exist
        sdir = sessions_dir / sid
        assert (sdir / "current" / "current_state.json").is_file()
        assert (sdir / "short_term" / "micro_events.jsonl").is_file()
        assert (sdir / "qa_history.jsonl").is_file()

        # Verify legacy EM²Mem HTTP endpoints read the exact same session cleanly!
        cur_resp = tc.get(f"/session/{sid}/current")
        assert cur_resp.status_code == 200
        assert cur_resp.json()["mcur_ready"] is True

        st_resp = tc.get(f"/session/{sid}/short_term")
        assert st_resp.status_code == 200
        assert st_resp.json()["short_term_ready"] is True
        assert st_resp.json()["event_count"] >= 2
        assert len(st_resp.json().get("recent_events", [])) >= 2

        hist_resp = tc.get(f"/session/{sid}/qa_history")
        assert hist_resp.status_code == 200
        assert len(hist_resp.json().get("items", [])) >= 1

        # Verify legacy /stream/start -> /stream/{id}/status -> /stream/{id}/end still works cleanly
        legacy_start = tc.post("/stream/start", json={"input_mode": "frame_audio_stream", "chunk_duration": 1})
        assert legacy_start.status_code == 200
        legacy_sid = legacy_start.json()["session_id"]
        assert tc.get(f"/stream/{legacy_sid}/status").status_code == 200
        assert tc.post(f"/stream/{legacy_sid}/end", json={}).status_code == 200

        # Verify memory edit & delete persist to M_st on disk
        mems = tc.get(f"/v2/sessions/{sid}/memories").json()["memories"]
        assert len(mems) >= 2
        target_mid = mems[0]["memory_id"]
        assert tc.put(f"/v2/sessions/{sid}/memories/{target_mid}", json={"content": "Updated EM2Mem event"}).status_code == 200
        assert tc.delete(f"/v2/sessions/{sid}/memories/{target_mid}").status_code == 200

        assert tc.post(f"/v2/sessions/{sid}/stop").status_code == 200
    app.state.platform.close()


def test_protocol_schemas_validate_examples():
    schemas_dir = REPO_ROOT / "src" / "protocols" / "schemas"
    examples_dir = REPO_ROOT / "src" / "protocols" / "examples"

    obs_schema = json.loads((schemas_dir / "observation.schema.json").read_text(encoding="utf-8"))
    obs_example = json.loads((examples_dir / "observation.example.json").read_text(encoding="utf-8"))
    jsonschema.validate(instance=obs_example, schema=obs_schema)

    evt_schema = json.loads((schemas_dir / "event.schema.json").read_text(encoding="utf-8"))
    evt_example = json.loads((examples_dir / "event.example.json").read_text(encoding="utf-8"))
    jsonschema.validate(instance=evt_example, schema=evt_schema)


def test_capabilities_and_compatibility_validation(client: TestClient):
    health = client.get("/v2/health")
    assert health.status_code == 200
    assert set(health.json()["registered_harnesses"]) >= {"em2mem_online", "streamharness"}

    caps = client.get("/v2/capabilities").json()
    assert len(caps["harnesses"]) >= 2
    assert len(caps["models"]) >= 3
    assert len(caps["profiles"]) >= 3

    # Valid StreamHarness combo
    ok = client.post(
        "/v2/models/check",
        json={
            "harness_id": "streamharness",
            "model_id": "mock-vlm",
            "transport_id": "http_frame_audio",
            "proactive_requested": True,
        },
    ).json()
    assert ok["compatible"] is True

    # Invalid: EM2Mem does not support proactive mode
    bad = client.post(
        "/v2/models/check",
        json={
            "harness_id": "em2mem_online",
            "model_id": "mock-vlm",
            "transport_id": "http_frame_audio",
            "proactive_requested": True,
        },
    ).json()
    assert bad["compatible"] is False
    assert any("proactive" in e.lower() for e in bad["errors"])

    # Invalid: unknown harness rejected before session creation
    bad_sess = client.post(
        "/v2/sessions",
        json={"harness_id": "arbitrary.module.EvilClass", "model_id": "mock-vlm"},
    )
    assert bad_sess.status_code == 422


def test_same_protocol_runs_both_harnesses_with_isolation(client: TestClient):
    # 1. StreamHarness session with proactive task + dedup + QA + memory CRUD
    lh_res = client.post(
        "/v2/sessions",
        json={
            "harness_id": "streamharness",
            "model_id": "mock-vlm",
            "transport_id": "http_frame_audio",
            "runtime": {
                "proactive": True,
                "memory": True,
                "min_perception_interval_s": 0.0,
                "min_proactive_interval_s": 0.0,
            },
        },
    )
    assert lh_res.status_code == 200
    lh_sid = lh_res.json()["session"]["session_id"]

    # Create proactive monitoring task
    task_res = client.post(
        f"/v2/sessions/{lh_sid}/tasks",
        json={
            "title": "Keys Watch",
            "instruction": "Alert me when keys are placed down.",
            "trigger_keywords": ["keys"],
        },
    )
    assert task_res.status_code == 200
    task_id = task_res.json()["task"]["task_id"]

    # Ingest text + image frame using unified protocol
    ing1 = client.post(
        f"/v2/sessions/{lh_sid}/text",
        json={"text": "Placed silver keys inside the red folder.", "sequence_id": 1},
    )
    assert ing1.status_code == 200 and ing1.json()["ack"]["accepted"] is True

    ing2 = client.post(
        f"/v2/sessions/{lh_sid}/frames",
        files={"frame": ("frame.jpg", b"\xff\xd8\xff\xd9", "image/jpeg")},
        data={"sequence_id": "2", "caption": "Red folder resting on the desk."},
    )
    assert ing2.status_code == 200 and ing2.json()["ack"]["accepted"] is True

    # Query StreamHarness
    qa_lh = client.post(
        f"/v2/sessions/{lh_sid}/query",
        json={"question": "Where are the keys?"},
    )
    assert qa_lh.status_code == 200
    assert len(qa_lh.json()["evidence"]) >= 1

    # Verify events persisted & proactive alert fired
    evts = client.get(f"/v2/sessions/{lh_sid}/events").json()["events"]
    evt_types = [e["event_type"] for e in evts]
    assert "agent.proactive_alert" in evt_types
    assert "agent.response" in evt_types

    # Verify memory CRUD
    mems = client.get(f"/v2/sessions/{lh_sid}/memories").json()["memories"]
    assert len(mems) >= 2
    target_mid = mems[0]["memory_id"]
    upd = client.put(f"/v2/sessions/{lh_sid}/memories/{target_mid}", json={"content": "Edited note"})
    assert upd.status_code == 200 and upd.json()["memory"]["version"] == 2
    assert client.delete(f"/v2/sessions/{lh_sid}/memories/{target_mid}").status_code == 200

    # Cancel task
    assert client.post(f"/v2/sessions/{lh_sid}/tasks/{task_id}/cancel").json()["task"]["status"] == "cancelled"

    # 2. EM2Mem Online session using the exact same observation/query protocol
    em_res = client.post(
        "/v2/sessions",
        json={
            "harness_id": "em2mem_online",
            "model_id": "mock-vlm",
            "transport_id": "http_frame_audio",
            "runtime": {"proactive": False, "memory": True},
        },
    )
    assert em_res.status_code == 200
    em_sid = em_res.json()["session"]["session_id"]

    assert client.post(
        f"/v2/sessions/{em_sid}/text",
        json={"text": "Attended group architecture review meeting.", "sequence_id": 1},
    ).status_code == 200

    # Session isolation check: EM2Mem session should NOT see StreamHarness memories
    em_mems = client.get(f"/v2/sessions/{em_sid}/memories").json()["memories"]
    assert len(em_mems) == 1
    assert "keys" not in em_mems[0]["content"].lower()

    qa_em = client.post(f"/v2/sessions/{em_sid}/query", json={"question": "What meeting did I attend?"})
    assert qa_em.status_code == 200
    assert "architecture" in qa_em.json()["answer"].lower()

    # EM2Mem does not implement TaskProvider -> returns 501 cleanly
    assert client.get(f"/v2/sessions/{em_sid}/tasks").status_code == 501

    # Device registration, binding, and telemetry
    dev = client.post(
        "/v2/devices/register",
        json={"device_id": "rokid_glass_01", "device_type": "rokid", "name": "Rokid Demo"},
    )
    assert dev.status_code == 200
    bind = client.post("/v2/devices/rokid_glass_01/bind", json={"session_id": lh_sid})
    assert bind.json()["device"]["session_id"] == lh_sid
    tel = client.post(
        "/v2/devices/rokid_glass_01/telemetry",
        json={"actual_fps": 1.0, "dropped_frames": 0, "temperature_c": 37.5},
    )
    assert tel.json()["device"]["telemetry"]["temperature_c"] == 37.5

    # Stop & delete sessions cleanly
    assert client.post(f"/v2/sessions/{lh_sid}/stop").json()["session"]["status"] == "stopped"
    assert client.post(f"/v2/sessions/{lh_sid}/text", json={"text": "after stop"}).status_code == 404
    assert client.delete(f"/v2/sessions/{em_sid}").json()["deleted"] is True


def test_harness_extensions_require_installation_and_deployment_opt_in(client, monkeypatch):
    from types import SimpleNamespace
    from contracts.capabilities import HarnessCapabilities
    from registries import plugins

    registry = client.app.state.platform.harness_registry
    loaded = []

    def load():
        loaded.append(True)
        return lambda: (HarnessCapabilities(id="test_plugin", name="Test", version="1"), dict)

    entry = SimpleNamespace(name="test_plugin", load=load)
    monkeypatch.setattr(plugins, "entry_points", lambda group: [entry])
    plugins.register_plugins(registry, "")
    assert not loaded
    assert client.post("/v2/sessions", json={"harness_id": "test_plugin", "model_id": "mock-vlm"}).status_code == 422
    with pytest.raises(ValueError):
        plugins.register_plugins(registry, "em2mem_online")
    plugins.register_plugins(registry, "test_plugin")
    assert loaded == [True]
    assert registry.create("test_plugin", {"test": 1}) == {"test": 1}
    with pytest.raises(ValueError):
        plugins.register_plugins(registry, "test_plugin")


def test_gemini_live_registration_and_runtime(client, monkeypatch):
    from harnesses.api_stream.gemini import GeminiLive

    async def start(self):
        assert self.model == "gemini-3.1-flash-live-preview"

    monkeypatch.setattr(GeminiLive, "start", start)
    caps = client.get("/v2/capabilities").json()
    live = next(item for item in caps["harnesses"] if item["id"] == "api_stream")
    assert all(h["id"] != "gemini_live" for h in caps["harnesses"])
    for model_id in ["gpt-4o-mini", "minicpm", "onestreamer"]:
        assert client.post("/v2/sessions", json={"harness_id":"api_stream", "model_id":model_id}).status_code == 422
    assert live["metadata"]["providers"] == ["gemini_live"]
    assert client.post("/v2/sessions", json={"harness_id": "api_stream", "model_id": "mock-vlm"}).status_code == 422
    response = client.post("/v2/sessions", json={"harness_id": "api_stream", "api_key": "fixture"})
    assert response.status_code == 200, response.text
    session = response.json()["session"]
    assert session["capabilities"]["id"] == "api_stream"
    assert session["capabilities"]["metadata"]["native_streaming"]
    assert client.post(f"/v2/sessions/{session['session_id']}/stop").status_code == 200


def test_public_playground_limits_models_and_scopes_sessions_to_cookie(tmp_path, monkeypatch):
    monkeypatch.setenv("LIGHTMEM_PUBLIC_PLAYGROUND", "1")
    monkeypatch.setenv("LIGHTMEM_HOSTED_MODELS", "mock-vlm")
    monkeypatch.setenv("LIGHTMEM_MEDIA_ROOT", str(tmp_path / "media"))
    app = create_app(include_legacy=False, repo_root=REPO_ROOT, db_path=tmp_path / "state.db")
    root = "/play/v2/sessions"
    with TestClient(app, base_url="https://testserver") as browser:
        body = {"harness_id": "em2mem_online", "model_id": "mock-vlm"}
        for override in [{"api_key": "visitor-key"}, {"device_id": "foo"}, {"model_id": "gpt-4o"}, {"harness_id": "streamharness_auto"},
                         {"base_url": "https://example.com"}, {"runtime": {"max_query_images": 10000}}]:
            assert browser.post(root, json={**body, **override}).status_code in (403, 422)
        created = browser.post(root, json=body)
        sid = created.json()["session"]["session_id"]
        assert len(browser.get(root).json()["sessions"]) == 1
        assert browser.get(f"{root}/{sid}/memories").status_code == 200
        assert browser.post(f"{root}/{sid}/observations", json={"payload_ref":"demo.jpg"}).status_code == 422
        for _ in range(2):
            assert browser.post(root, json=body).status_code == 200
        assert browser.post(root, json=body).status_code == 429
        browser.cookies.clear()
        assert browser.get(root).json()["sessions"] == []
        assert browser.get(f"{root}/{sid}/memories").status_code == 404
        assert browser.post(f"{root}/{sid}/stop").status_code == 404
    app.state.platform.close()


def test_hosted_catalog_and_cockpit(tmp_path, monkeypatch):
    monkeypatch.setenv("LIGHTMEM_PUBLIC_PLAYGROUND", "1")
    monkeypatch.setenv("LIGHTMEM_AUTO_SIMULATION", "1")
    monkeypatch.setenv("LIGHTMEM_HOSTED_MODELS", "mock-vlm,gpt-4o-mini,Qwen3-VL-8B-Instruct")
    monkeypatch.setenv("OPENAI_API_KEY", "test-backend-only")
    monkeypatch.delenv("EM2MEM_LOCAL_LLM_BASE_URL", raising=False)
    monkeypatch.setenv("LIGHTMEM_MEDIA_ROOT", str(tmp_path / "media"))
    app = create_app(include_legacy=False, repo_root=REPO_ROOT, db_path=tmp_path / "state.db")
    with TestClient(app, base_url="https://testserver") as browser:
        caps = browser.get("/v2/capabilities").json()
        models = {m["id"]: m for m in caps["models"]}
        assert models["gpt-4o-mini"]["available"]
        assert not models["Qwen3-VL-8B-Instruct"]["available"]
        assert not any(models[mid]["available"] for mid in ("onestreamer", "minicpm"))
        assert "test-backend-only" not in json.dumps(caps)
        root = "/play/v2/sessions"
        assert browser.post(root, json={"harness_id":"em2mem_online", "model_id":"Qwen3-VL-8B-Instruct"}).status_code == 403
        assert browser.post(root, json={"harness_id":"streamharness", "model_id":"gpt-4o-mini"}).status_code == 403
        for harness in ("em2mem_online", "streamharness_auto"):
            body = {"harness_id":harness, "model_id":"mock-vlm" if harness.endswith("_auto") else "gpt-4o-mini"}
            result = browser.post(root, json=body)
            assert result.status_code == 200, result.text
            assert "test-backend-only" not in result.text
            session = result.json()["session"]
            assert session["capabilities"]["id"] == harness
            if harness.endswith("_auto"):
                assert session["capabilities"]["metadata"]["simulation"]
            assert browser.post(root + "/" + session["session_id"] + "/stop").is_success
    app.state.platform.close()
