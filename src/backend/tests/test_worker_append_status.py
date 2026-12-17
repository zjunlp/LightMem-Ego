"""Exercise the memory worker with real queue files and offline episode data."""
import sys

import pytest

import online_memory_worker as worker
from online_pipeline.stream_timeline import read_timeline_events
from online_preprocess.io_utils import read_json, write_json_atomic
from online_preprocess.task_queue import enqueue_memory_task, ensure_queue_dirs


@pytest.fixture
def append(tmp_path, monkeypatch):
    for key, value in {
        "EM2MEM_MEMORY_GENERATION_BACKEND": "rule",
        "EM2MEM_INCREMENTAL_GRAPH_BACKEND": "rule",
        "EM2MEM_INCREMENTAL_DIRTY_MULTISCALE_BACKEND": "rule",
        "EM2MEM_INCREMENTAL_REFRESH_HIPPORAG_CACHE": "0",
        "EM2MEM_INCREMENTAL_REFRESH_HIPPORAG_CACHE_ON_NOOP": "0",
        "EM2MEM_AUTO_VISUAL_EMBEDDING": "0",
        "EM2MEM_AUTO_QUERY_WARMUP_ON_MEMORY_READY": "1",
    }.items():
        monkeypatch.setenv(key, value)
    monkeypatch.setattr(sys, "argv", [
        "online_memory_worker.py", "--project-root", str(tmp_path), "--sessions-root", str(tmp_path), "--once",
    ])
    session = tmp_path / "s"
    episodes = [
        dict(episode_id=f"e{i}", doc_id=f"d{i}", version=1, start_time=i * 30, end_time=(i + 1) * 30,
             fine_caption=f"Reading book {i}.")
        for i in range(2)
    ]
    write_json_atomic(session / "em2mem/mst_episodic/mst_30sec_episodes.json", episodes)
    dirs = ensure_queue_dirs(tmp_path)

    def run(ids, available, *, queue="memory_done", skip_semantic=False):
        write_json_atomic(session / "evidence/mst_session_evidence.json", episodes[:available])
        path = enqueue_memory_task(tmp_path, "s", update_mode="incremental_append", source="mst_episodic",
                                   episode_ids=ids, skip_semantic=skip_semantic)
        worker.main()
        task = read_json(dirs[queue] / path.name)
        status = read_json(session / "status.json")
        assert task["error"] == status["error"]
        assert task["result"]["status"] == status["outputs"]["status"]
        assert not list(dirs["memory_in_progress"].glob("*.json"))
        return status

    return run


def test_missing_evidence_fails_without_warmup_and_retry_publishes(append, tmp_path):
    status = append(["e0"], 0, queue="memory_failed")
    assert status["status"] == "failed" and "e0" in status["error"]
    assert status["outputs"]["failed_episode_ids"] == ["e0"]
    assert read_timeline_events(tmp_path / "s")[-1]["event_type"] == "memory_append_failed"
    queued = ensure_queue_dirs(tmp_path)["query_queued"]
    assert not list(queued.glob("*.json"))
    retried = append(["e0"], 1)
    assert retried["stage"] == "memory_incremental_ready" and retried["error"] is None
    assert retried["outputs"]["failed_episode_ids"] == []
    assert len(list(queued.glob("*.json"))) == 1


def test_partial_batch_keeps_successes_and_retries_only_missing_episodes(append):
    status = append(["e0", "e1"], 1, queue="memory_failed")
    assert status["status"] == "partial" and "e1" in status["error"]
    assert status["outputs"]["appended_episode_ids"] == ["e0"]
    assert status["outputs"]["failed_episode_ids"] == ["e1"]
    retried = append(["e0", "e1"], 2)
    assert retried["outputs"]["appended_episode_ids"] == ["e1"]
    assert retried["outputs"]["skipped_episode_ids"] == ["e0"]


def test_published_snapshot_survives_failure_without_spurious_warmup(append, tmp_path, monkeypatch):
    warmed = []
    monkeypatch.setattr(worker, "enqueue_query_warmup_task", lambda *args, **kwargs: warmed.append(args))
    pending = append(["e0"], 1, skip_semantic=True)
    assert pending["status"] == "done" and pending["stage"] == "memory_incremental_graph_semantic_pending"
    repaired = append(["e0"], 1)
    assert repaired["outputs"]["repaired_episode_ids"] == ["e0"]
    assert len(warmed) == 2
    config = tmp_path / "s/em2mem/memory_config.json"
    published = read_json(config)["latest_snapshot_path"]
    assert append(["e0"], 1)["stage"] == "memory_incremental_unchanged"
    assert append(["e1"], 1, queue="memory_failed")["status"] == "failed"
    assert read_json(config)["latest_snapshot_path"] == published
    assert len(warmed) == 2


def test_failed_index_build_does_not_finish_or_warm_session(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", [
        "online_memory_worker.py", "--project-root", str(tmp_path), "--sessions-root", str(tmp_path),
        "--no-auto-visual-embedding", "--once",
    ])
    monkeypatch.setattr(worker, "build_online_em2mem_memory", lambda **kwargs: None)
    monkeypatch.setattr(worker, "_build_retrieval_artifacts_isolated",
                        lambda **kwargs: {"status": "failed", "returncode": 1})
    monkeypatch.setenv("EM2MEM_AUTO_QUERY_WARMUP_ON_MEMORY_READY", "1")
    task = enqueue_memory_task(tmp_path, "s", source="legacy_evidence")
    worker.main()
    dirs = ensure_queue_dirs(tmp_path)
    assert (dirs["memory_failed"] / task.name).is_file()
    assert not list(dirs["query_queued"].glob("*.json"))
    status = read_json(tmp_path / "s/status.json")
    assert status["status"] == "failed" and "index build failed" in status["error"]
