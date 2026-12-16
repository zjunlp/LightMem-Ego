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
def client(tmp_path: Path):
    app = create_app(include_legacy=False, repo_root=REPO_ROOT, db_path=tmp_path / "test_platform.sqlite3")
    with TestClient(app) as tc:
        yield tc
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
    assert set(health.json()["registered_harnesses"]) >= {"em2mem_online", "lightharness"}

    caps = client.get("/v2/capabilities").json()
    assert len(caps["harnesses"]) >= 2
    assert len(caps["models"]) >= 3
    assert len(caps["profiles"]) >= 3

    # Valid LightHarness combo
    ok = client.post(
        "/v2/models/check",
        json={
            "harness_id": "lightharness",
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
    # 1. LightHarness session with proactive task + dedup + QA + memory CRUD
    lh_res = client.post(
        "/v2/sessions",
        json={
            "harness_id": "lightharness",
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

    # Query LightHarness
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

    # Session isolation check: EM2Mem session should NOT see LightHarness memories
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
