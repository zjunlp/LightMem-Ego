"""Network-free tests of the online construction and evidence budget."""
from concurrent.futures import Future
from threading import Event
from unittest.mock import Mock

import numpy as np
import pytest

from harnesses.em2mem_online.memory.short_term import MSTStore
from harnesses.em2mem_online.memory.stream_builder import StreamingMemoryBuilder
from harnesses.em2mem_online.query.evidence_budget import evidence_budget


def test_stream_publishes_in_order_with_an_incomplete_tail_and_visual_gap(tmp_path, monkeypatch):
    from harnesses.em2mem_online.memory.stream_builder import MicroEventRefiner
    import json

    monkeypatch.setenv("EM2MEM_AUTO_VISUAL_EMBEDDING", "0")
    monkeypatch.setenv("EM2MEM_INCREMENTAL_REFRESH_HIPPORAG_CACHE", "0")
    monkeypatch.setenv("EM2MEM_MST_SEMANTIC_ENABLED", "0")
    folder = tmp_path / "sessions" / "video"
    store = MSTStore(folder)
    rows = store.append_events([
        {"event_id": f"event{i}", "start_time": a, "end_time": b,
         "keyframes": [{"timestamp": a, "path": f"{i}.jpg"}]}
        for i, (a, b) in enumerate([(0, 30), (30, 60), (60, 66)])])
    second_done = Event()
    published = []

    def refine(self, event, folder):
        if event["event_id"] == "event0":
            assert second_done.wait(5)
        elif event["event_id"] == "event1":
            second_done.set()
        else:
            pytest.fail("Excluded media must never reach the model")
        return dict(event, status="refined", needs_refine=False, version=2,
                    event_caption_refined="An observation", visual_objects=[{"name": "book"}])

    monkeypatch.setattr(MicroEventRefiner, "refine_event", refine)
    with StreamingMemoryBuilder(folder, "test", workers=2, realtime=True, excluded_intervals=[(60, 66)],
                                transcribe=lambda event: [{"text": "hello"}],
                                report=lambda kind, end, _: published.append(end) if kind == "published" else None) as runner:
        runner.submit(rows)
    assert published == [30, 60, 66]
    episodes = json.loads((folder / "em2mem/mst_episodic/mst_30sec_episodes.json").read_text())
    assert [e["end_time"] for e in episodes] == [30, 60, 66]
    assert episodes[-1]["keyframe_paths"] == []
    assert episodes[-1]["transcript"] == "hello"
    assert store.archive_by_ids(["event2"])[0]["refine"]["media_rejected"]


def test_failed_window_blocks_later_snapshots(tmp_path, monkeypatch):
    first, second = Future(), Future()
    first.set_exception(ValueError("invalid window"))
    second.set_result(["later"])
    with StreamingMemoryBuilder(tmp_path, "test") as runner:
        commit = Mock()
        monkeypatch.setattr(runner, "_commit", commit)
        with pytest.raises(ValueError):
            runner._publish(30, first, False)
        with pytest.raises(RuntimeError):
            runner._publish(60, second, False)
        commit.assert_not_called()


def test_simple_questions_compact_only_optional_evidence(monkeypatch):
    monkeypatch.setenv("EM2MEM_PROMPT_EVIDENCE_TOKENS", "6000")
    monkeypatch.setenv("EM2MEM_ADAPTIVE_EVIDENCE", "1")
    def budget(query, windows=0, constraints=None):
        return evidence_budget(query, constraints or {}, query_type="general_qa", event_count=2,
                               window_count=windows, image_limit=9)
    assert budget("基准叫什么名字？") == {"mode": "fact", "tokens": 2400, "images": 3}
    assert budget("15秒时叫什么名字？", 1)["mode"] == "full"
    assert budget("两个人分别叫什么名字？")["mode"] == "full"
    assert budget("叫什么名字？", constraints={"summary": True})["mode"] == "full"
    monkeypatch.setenv("EM2MEM_ADAPTIVE_EVIDENCE", "0")
    assert budget("基准叫什么名字？")["images"] == 9


def test_dense_append_reads_previous_matrix_without_per_document_files(tmp_path, monkeypatch):
    from retrieval_source_helpers import EPISODIC, FakeEmbedding, EARLY, LATE, LATE_CUTOFF
    def load(rows):
        memory = EPISODIC.EpisodicMemoryRAG(FakeEmbedding(), None, None, granularities=["30sec"])
        memory.dense_cache_dir = str(tmp_path)
        memory.load_captions_from_data({"30sec": rows})
        memory.index(LATE_CUTOFF)
        return memory

    first = load([EARLY])
    original = np.load
    paths = []
    def track(path, **kwargs):
        paths.append(str(path))
        return original(path, **kwargs)
    monkeypatch.setattr(np, "load", track)
    second = load([EARLY, LATE])
    assert len([p for p in paths if "text_vectors" in p]) == 1
    assert second.embedding_model.calls == ["beta task"]
    np.testing.assert_equal(first.doc_embeddings["30sec"][0], second.doc_embeddings["30sec"][0])
    assert len(second.doc_end_times["30sec"]) == 2


def test_approximate_points_keep_disjoint_ranges_and_exact_points_stay_exact():
    from harnesses.em2mem_online.reasoning.query_constraints import parse_query_constraints, constraint_windows
    parse = lambda q: constraint_windows(parse_query_constraints(q, latest=200))
    assert parse("约第45秒和第165秒左右") == [[43., 47.], [163., 167.]]
    assert parse("第45秒和第165秒") == [[45., 45.], [165., 165.]]
    assert parse("最后一个镜头拍了什么") == [[195., 200.]]
    assert parse("last frame") == [[200., 200.]]


def test_approximate_frames_are_reserved_by_distance_across_events(tmp_path):
    from harnesses.em2mem_online.query.evidence_packer import EvidencePacker
    from harnesses.em2mem_online.reasoning.query_constraints import parse_query_constraints

    query = "第15秒左右和第45秒左右分别是什么？"
    constraints = parse_query_constraints(query, latest=60)
    events = [{"evidence_id": name, "start_time": t, "end_time": t+30}
              for name, t in (("a", 0), ("b", 30))]
    frames = []
    for t in (13, 14.5, 17, 43, 45, 47):
        path = tmp_path / f"{t}.jpg"
        path.touch()
        frames.append({"evidence_id": "a" if t < 30 else "b", "timestamp": t, "path": str(path)})
    ordered = EvidencePacker(tmp_path)._order_event_frames(
        query, frames, events, 2, total_images=2, windows=constraints["time_ranges"],
        query_constraints=constraints)
    assert [frame["timestamp"] for frame in ordered[:2]] == [14.5, 45]


def test_narrow_visual_prompt_needs_matching_captures_and_retains_audio():
    from harnesses.em2mem_online.retrieval.evidence_content import prompt_evidence
    item = {"evidence_id": "a", "start_time": 0, "end_time": 30, "caption": "Earlier scene",
            "transcript": "Voice", "visual_observations": [
                {"timestamp": 2, "description": "unrelated"}, {"timestamp": 15, "description": "focus"}]}
    labels = [{"capture_time_seconds": 15, "evidence_id": "a"}]
    query = "第15秒左右出现什么？"
    view, _ = prompt_evidence(query, [item], image_labels=labels)
    assert "Earlier scene" not in str(view) and "unrelated" not in str(view)
    assert view[0]["capture_seconds"] == [15] and "focus" not in str(view)
    for question, captures in [(query, []), (query, [dict(labels[0], evidence_id="b")]),
                               ("第15秒左右和第25秒左右出现什么？", labels),
                               ("第15秒左右听到什么？", labels)]:
        packed, _ = prompt_evidence(question, [item], image_labels=captures)
        assert packed[0]["caption"] == "Earlier scene" and packed[0]["transcript"]


def test_sparse_windows_include_crossing_events_and_only_seal_on_end(monkeypatch):
    from harnesses.em2mem_online.memory.short_term.refine_status import build_refined_ready_windows

    store = Mock(session_id="example")
    store.get_state.return_value = {}
    events = [dict(event_id="spanning", start_time=25, end_time=60, status="refined"),
              dict(event_id="tail", start_time=30000, end_time=30002, status="final")]
    monkeypatch.setenv("EM2MEM_ALIGN_EPISODE_WINDOWS", "1")
    windows, _ = build_refined_ready_windows(store, events=events)
    assert [w["start_time"] for w in windows] == [0, 30, 30000]
    assert not windows[-1]["is_closed_window"]
    events[-1]["boundary_reason"] = "stream_end"
    windows, status = build_refined_ready_windows(store, events=events)
    assert windows[-1]["end_time"] == 30002
    assert status["ready_30s_window_count"] == 3
    assert windows[0]["event_ids"] == windows[1]["event_ids"] == ["spanning"]


def test_frame_dedup_decodes_only_colliding_capture_times(tmp_path, monkeypatch):
    from harnesses.em2mem_online.query.evidence_packer import EvidencePacker

    packer = EvidencePacker(tmp_path)
    decode = Mock(return_value=("same",))
    monkeypatch.setattr(packer, "_content_signature", decode)
    frames = []
    for i, timestamp in enumerate([0, 1, 2, 1]):
        path = f"img{i}.jpg"
        (tmp_path / path).touch()
        frames.append({"path": path, "timestamp": timestamp})
    selected, removed = packer._dedup_frames(frames, None)
    assert [f["timestamp"] for f in selected] == [0, 1, 2]
    assert removed == 1 and selected[1]["duplicate_provenance"][0]["path"] == "img3.jpg"
    assert {call.args[0] for call in decode.call_args_list} == {"img1.jpg", "img3.jpg"}
