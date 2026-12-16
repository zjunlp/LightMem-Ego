"""Real session locks and snapshots, deterministic offline visual encoding."""
import fcntl
from unittest.mock import patch

import pytest

import online_visual_embedding_builder as visual
from online_memory_incremental.incremental_store import IncrementalMemoryAppender
from online_memory_incremental.snapshot_manager import pin_query_snapshot
from online_preprocess.io_utils import read_json, write_json_atomic
from online_preprocess.task_queue import list_queued_visual_tasks


@pytest.fixture
def app(tmp_path, monkeypatch):
    for name in ("MEMORY_GENERATION_BACKEND", "INCREMENTAL_GRAPH_BACKEND", "INCREMENTAL_DIRTY_MULTISCALE_BACKEND"):
        monkeypatch.setenv(f"EM2MEM_{name}", "rule")
    monkeypatch.setenv("EM2MEM_INCREMENTAL_REFRESH_HIPPORAG_CACHE", "0")
    monkeypatch.setenv("EM2MEM_INCREMENTAL_REFRESH_HIPPORAG_CACHE_ON_NOOP", "0")
    monkeypatch.setenv("EM2MEM_AUTO_VISUAL_EMBEDDING", "1")
    return IncrementalMemoryAppender(session_id="s", sessions_root=tmp_path, project_root=tmp_path)


def append(app, number, *, path=None):
    evidence = app.session_dir / "evidence/mst_session_evidence.json"
    rows = read_json(evidence, [])
    image = path or f"frame{number}.jpg"
    rows.append(dict(session_id="s", episode_id=f"e{number}", doc_id=f"d{number}", segment_id=f"seg{number}",
                     start_time=30 * (number - 1), end_time=30 * number, fine_caption=f"Reading book {number}",
                     keyframe_paths=[image], version=2))
    write_json_atomic(evidence, rows)
    write_json_atomic(app.session_dir / "em2mem/mst_episodic/mst_30sec_episodes.json", rows)
    (app.session_dir / image).touch()
    app.append_ready_episodes(episode_ids=[f"e{number}"])
    tasks = [read_json(p) for p in list_queued_visual_tasks(app.project_root)]
    return next(task for task in tasks if task["target_visual_version"] == number)


def complete(app, task):
    visual.append_visual_embeddings("s", app.sessions_root, task["keyframe_paths"], task["episode_ids"],
                                    task["target_visual_version"], backend="mock")


def test_slow_visual_append_preserves_newer_query_snapshot(app, monkeypatch):
    first = append(app, 1)
    runtime = visual.get_global_vlm2vec_runtime(backend="mock")
    encode = runtime.encode_images

    def interleave(paths):
        # Fail instead of hanging if encoding ever runs under the writer lock.
        with (app.session_dir / "memory/memory_mutation.lock").open("a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        append(app, 2)
        return encode(paths)

    monkeypatch.setattr(runtime, "encode_images", interleave)
    complete(app, first)
    config = app.load_memory_config()
    assert config["memory_version"] == config["latest_snapshot_version"] == 2
    assert config["latest_visual_ready_version"] == 1
    assert config["lag"]["visual_lagging"] and not config["long_term_full_ready"]
    assert config["building_versions"]["visual"] == 2
    pinned = pin_query_snapshot(app.session_dir, config)
    rows = read_json(app.session_dir / pinned["em2mem_files"]["caption_30sec"])
    assert [row["doc_id"] for row in rows] == ["d1", "d2"]


def test_visual_completion_leaves_graph_failure_repairable(app):
    with patch("online_memory_incremental.incremental_store.generate_graph_delta", side_effect=OSError("offline")):
        task = append(app, 1)
    complete(app, task)
    complete(app, task)  # duplicate delivery has no new images
    entry = app.append_log.latest_by_episode()["e1"]
    assert entry["status"] == "graph_semantic_pending"
    assert entry["episode_version"] == 2 and entry["visual_version"] == 1
    assert entry["graph_version"] is None and entry["semantic_memory_version"] is None
    assert app.append_ready_episodes().repaired_episode_ids == ["e1"]
    assert app.append_log.latest_by_episode()["e1"]["status"] == "fully_ready"


def test_duplicate_frame_advances_checkpoint_and_stale_retry_cannot_replace_it(app):
    first = append(app, 1)
    complete(app, first)
    second = append(app, 2, path="frame1.jpg")
    complete(app, second)
    config = app.load_memory_config()
    assert config["visual_item_count"] == 1
    assert app.append_log.latest_by_episode()["e2"]["status"] == "fully_ready"
    assert pin_query_snapshot(app.session_dir, config)["visual_version"] == 2
    complete(app, first)
    assert app.load_memory_config() == config


def test_late_delta_merges_distinct_frames_without_regressing_visual_version(app):
    first = append(app, 1)
    second = append(app, 2)
    complete(app, second)
    complete(app, first)
    config = app.load_memory_config()
    pinned = pin_query_snapshot(app.session_dir, config)
    assert pinned["visual_version"] == 2
    items = visual.read_visual_items(app.session_dir / pinned["visual_items_path"])
    assert [item["image_path"] for item in items] == ["frame2.jpg", "frame1.jpg"]


def test_slow_full_build_cannot_replace_an_index_published_during_encoding(app, monkeypatch):
    first = append(app, 1)
    runtime = visual.get_global_vlm2vec_runtime(backend="mock")
    encode = runtime.encode_images
    published = {}

    def interleave(paths):
        monkeypatch.setattr(runtime, "encode_images", encode)
        complete(app, first)
        published.update(app.load_memory_config())
        return encode(paths)

    monkeypatch.setattr(runtime, "encode_images", interleave)
    visual.build_visual_embeddings("s", app.sessions_root, backend="mock")
    assert app.load_memory_config() == published


@pytest.mark.parametrize("status,stage", [
    ("partial", "memory_incremental_partial"),
    ("failed", "memory_incremental_failed"),
    ("done", "memory_incremental_graph_semantic_pending"),
])
def test_visual_completion_preserves_memory_status(app, status, stage):
    task = append(app, 1)
    path = app.session_dir / "status.json"
    write_json_atomic(path, {"status": status, "stage": stage, "progress": 70})
    complete(app, task)
    result = read_json(path)
    assert result["visual_stage"] == "visual_embedding_ready"
    assert result["stage"] == stage and result["progress"] == 70
