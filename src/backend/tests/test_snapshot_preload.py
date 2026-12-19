"""Offline regression checks for speculative loading and two-event retrieval."""
import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from em2mem.embedding.embedding_wrapper import EmbeddingModel
from harnesses.em2mem_online.model_context import QueryModel, query_model
from harnesses.em2mem_online.query import query_engine
from harnesses.em2mem_online.query.event_comparison import comparison_parts, comparison_vectors, shortlist
from harnesses.em2mem_online.query.snapshot_preload import SnapshotPreloader


def publish(directory, path, *, lag=False):
    folder = directory / "em2mem"
    folder.mkdir(exist_ok=True)
    tmp = folder / "tmp.json"
    tmp.write_text(json.dumps(dict(latest_snapshot_path=path, latest_snapshot_version=1,
                                   status="memory_ready", lag={"semantic_lagging": lag})))
    tmp.replace(folder / "memory_config.json")


def test_preload_coalesces_and_releases_old_engine_after_borrow(tmp_path, monkeypatch):
    profile = QueryModel("model", "fixture", "test")
    first = Event()
    release = Event()
    calls = []

    def load(sid, sessions_root, *, preload_frames=False, snapshot_vectors=None):
        assert preload_frames and snapshot_vectors is reader.vectors
        assert query_model.get() is profile
        config = sessions_root / sid / "em2mem/memory_config.json"
        data = json.loads(config.read_text())
        engine = Mock(memory_config=data, active_query_memory_version=1, last_accessed_at=10**12)
        engine.needs_reload.side_effect = lambda: json.loads(config.read_text()) != data
        calls.append(engine)
        if len(calls) == 1:
            first.set()
            assert release.wait(5)
        return engine

    monkeypatch.setattr(query_engine, "load_query_engine", load)
    publish(tmp_path, "first")
    reader = SnapshotPreloader(tmp_path, profile, interval=.005).start()
    try:
        assert first.wait(5)
        publish(tmp_path, "intermediate")
        publish(tmp_path, "latest")
    finally:
        release.set()
        reader.close(drain=True)
    assert [e.memory_config["latest_snapshot_path"] for e in calls] == ["first", "latest"]
    calls[0].close.assert_called_once()
    with profile.engine_cache.borrow(tmp_path.name, load) as (engine, hit, elapsed):
        assert hit and not elapsed and engine is calls[1]
        publish(tmp_path, "same-version-new-path")
        reader.refresh()
        engine.close.assert_not_called()
    engine.close.assert_called_once()
    assert query_model.get() is None
    profile.engine_cache.clear()


def test_preload_skips_lag_and_does_not_retry_failed_generation(tmp_path, monkeypatch):
    profile = QueryModel("model", "fixture", "test")
    loader = Mock(side_effect=TimeoutError("transient"))
    monkeypatch.setattr(query_engine, "load_query_engine", loader)
    reports = []
    reader = SnapshotPreloader(tmp_path, profile, report=lambda *args: reports.append(args))
    reader.refresh()
    publish(tmp_path, "fast", lag=True)
    reader.refresh()
    loader.assert_not_called()
    publish(tmp_path, "complete")
    reader.refresh()
    reader.refresh()
    loader.assert_called_once()
    assert reports[0][:2] == ("TimeoutError", 1)
    assert query_model.get() is None


def test_batch_preserves_order_duplicates_and_identity(monkeypatch):
    monkeypatch.setenv("EM2MEM_TEXT_EMBED_BACKEND", "openai")
    model = EmbeddingModel(device="cpu")
    model.encode_text = Mock(side_effect=[np.eye(2), [[2, 3]], [[4, 5]]])
    values = model.encode_queries(["a", "b", "a"])
    np.testing.assert_array_equal(values, [[1, 0], [0, 1], [1, 0]])
    values[:] = 0
    np.testing.assert_array_equal(model.encode_query("a"), [[1, 0]])
    np.testing.assert_array_equal(model.encode_queries(["b", "c"]), [[0, 1], [2, 3]])
    assert model.encode_text.call_count == 2
    assert model.encode_text.call_args.args == ("c",)
    model.text_model_name = "new"
    np.testing.assert_array_equal(model.encode_query("a"), [[4, 5]])


@pytest.mark.parametrize("query,expected", [
    ("先看到红色汽车，还是先看到蓝色背包？", ("红色汽车", "蓝色背包")),
    ("视频中跑步和吃饭的画面，哪个先出现？", ("跑步", "吃饭")),
    ("Which came first, making tea or opening the box?", ("making tea", "opening the box")),
    ("先看到红色汽车还是先看到蓝色背包和眼镜？", None),
    ("冰箱和书包分别在哪里？", None),
    ("是否先出现红衣人还是先出现自行车？", None),
])
def test_comparison_scope(query, expected):
    assert comparison_parts(query, {}) == expected
    assert comparison_parts(query, {"time_explicit": True}) is None
    assert comparison_parts(query, {"summary": True}) is None


def test_shortlist_protects_each_side_boundaries_and_supplements():
    events = [{"doc_id": str(i)} for i in range(9)]
    events[0]["supplemental"] = True
    docs = np.array([[0, 0], [0, 0], [1, 0], [.8, 0], [0, 0],
                     [0, 0], [0, 0], [0, 1], [0, .8]])
    episodic = SimpleNamespace(doc_embeddings={"30sec": docs},
                               doc_pos_by_doc_id={"30sec": {str(i): i for i in range(9)}})
    selected = shortlist(events, episodic, np.eye(2))
    assert [row["doc_id"] for row in selected] == ["0", "1", "2", "3", "6", "7", "8"]
    assert shortlist(events, episodic, np.zeros((2, 2))) is events
    assert shortlist(events, episodic, np.ones((2, 3))) is events
    assert shortlist(events, episodic, None) is events
    assert events[1] not in shortlist(events[2:], episodic, np.eye(2))
    docs[::] = .5
    assert shortlist(events, episodic, np.eye(2)) is events


def test_comparison_embedding_failure_keeps_normal_query(monkeypatch):
    monkeypatch.setenv("EM2MEM_COMPARE_EVENTS", "1")
    model = Mock(text_backend="openai")
    model.encode_queries.side_effect = ValueError("batch not accepted")
    memory = SimpleNamespace(embedding_model=model, episodic_memory=SimpleNamespace(
        doc_embeddings={"30sec": np.eye(6)}))
    question = "红车和绿车哪个先出现？"
    assert comparison_vectors(memory, question, {}) is None
    model.encode_queries.assert_called_once_with([question, "红车", "绿车"])
    monkeypatch.setenv("EM2MEM_COMPARE_EVENTS", "0")
    assert comparison_vectors(memory, question, {}) is None
    assert model.encode_queries.call_count == 1


def test_gaps_cannot_borrow_surrounding_visual_actions():
    from harnesses.em2mem_online.retrieval.evidence_content import prompt_evidence

    row = dict(evidence_id="event", start_time=30, end_time=60, caption="A later scene",
               transcript="Speech", source_micro_events=[
                   dict(start_time=30, end_time=40, visual_unavailable=True)])
    gap, _ = prompt_evidence("第35秒左右出现什么？", [row])
    assert gap[0]["missing_visual_intervals"] == [[33, 37]]
    assert "later scene" not in str(gap)
    for query in ("第35秒听到了什么？", "第40秒出现什么？", "第35秒和第50秒分别出现什么？"):
        evidence, _ = prompt_evidence(query, [row])
        assert evidence[0]["caption"] == row["caption"]


def test_published_gap_and_previous_caption_format_agree():
    from harnesses.em2mem_online.memory.long_term.evidence_to_em2mem import evidence_doc_to_caption_item
    from harnesses.em2mem_online.memory.build_policy import VISUAL_GAP_CAPTION
    from harnesses.em2mem_online.retrieval.evidence_content import prompt_evidence

    item = evidence_doc_to_caption_item("sample", {
        "start_time": 30, "end_time": 60,
        "source_micro_events": [
            {"start_time": 30, "end_time": 40, "visual_unavailable": True},
            {"start_time": 40, "end_time": 60, "caption": "Later"}],
    }, 1)
    assert item["visual_gaps"] == [{"start_time": 30, "end_time": 40}]
    base = dict(evidence_id="id", start_time=30, end_time=60)
    for candidate in (dict(base, metadata=item, caption="Later"),
                      dict(base, caption=f"30.0-40.0s: {VISUAL_GAP_CAPTION} 40.0-60.0s: Later")):
        packed, _ = prompt_evidence("第35秒左右出现什么？", [candidate])
        assert packed[0]["missing_visual_intervals"] == [[33, 37]]
        assert "Later" not in str(packed)
