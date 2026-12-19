"""CPU-only regression checks for incremental hosted indexing and ordered publication."""
import base64
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from em2mem.embedding.openai_embedding import OpenAITextEmbeddingModel
from em2mem.embedding.snapshot_vectors import SnapshotVectors, read_vector
from harnesses.em2mem_online.memory.stream_builder import StreamingMemoryBuilder, MicroEventRefiner, MSTStore


def hosted(monkeypatch, create):
    client = Mock()
    client.embeddings.create.side_effect = create
    monkeypatch.setattr("openai.OpenAI", lambda **kwargs: client)
    monkeypatch.setenv("EM2MEM_EMBED_INFLIGHT", "2")
    return OpenAITextEmbeddingModel("text-embedding-3-small")


def test_hosted_batches_overlap_but_preserve_order(monkeypatch):
    second = Event()

    def create(input, encoding_format, **kwargs):
        assert encoding_format == "base64"
        if input[0] == "0":
            assert second.wait(3)
        else:
            second.set()
        rows = [SimpleNamespace(index=i, embedding=base64.b64encode(
            np.array([int(s), 1], dtype="<f4").tobytes()).decode()) for i, s in enumerate(input)]
        return SimpleNamespace(data=rows[::-1])

    model = hosted(monkeypatch, create)
    try:
        result = model.encode_text([str(i) for i in range(68)], batch_size=128)
        assert model.client.embeddings.create.call_count == 3
        np.testing.assert_array_equal(result[:, 0], np.arange(68))
    finally:
        model.close()


def test_format_fallback_is_specific_and_remembered(monkeypatch):
    class Rejection(Exception):
        status_code = 400

    calls = []

    def create(input, encoding_format, **kwargs):
        calls.append(encoding_format)
        if input == ["invalid"]:
            raise Rejection("invalid input")
        if encoding_format == "base64":
            raise Rejection("unsupported encoding_format")
        return SimpleNamespace(data=[SimpleNamespace(index=0, embedding=[1., 0.])])

    model = hosted(monkeypatch, create)
    try:
        with pytest.raises(Rejection):
            model.encode_text("invalid")
        model.encode_text("one")
        model.encode_text("two")
        assert calls == ["base64", "base64", "float", "float"]
    finally:
        model.close()


def test_hot_rows_are_independent_readonly_and_bounded(tmp_path):
    hot = SnapshotVectors(budget=8)
    source = np.eye(2, dtype=np.float32)
    hot.remember("a", source[0])
    source[:] = 9
    value = read_vector("a", 2, hot)
    assert not value.flags.writeable and value.tolist() == [1, 0]
    hot.remember("b", source[1])
    assert hot.get("a") is None
    assert SnapshotVectors().get("b") is None
    path = tmp_path / "c.npy"
    np.save(path, np.array([np.nan, 1]))
    with pytest.raises(ValueError):
        read_vector(path, 2, hot)
    assert hot.get(path) is None


def test_unchanged_frame_descriptions_need_no_disk_or_remote_reload(tmp_path, monkeypatch):
    from retrieval_source_helpers import EPISODIC

    hot = SnapshotVectors()
    model = SimpleNamespace(text_model_name="hosted", dimension=2, text_backend="openai",
                            encode_text=Mock(side_effect=[np.eye(2), [[1, 1]], [[2, 2]]]))

    def load(texts):
        rag = EPISODIC.EpisodicMemoryRAG.__new__(EPISODIC.EpisodicMemoryRAG)
        rag.embedding_model = model
        rag.snapshot_vectors = hot
        rag.dense_cache_dir = str(tmp_path)
        return rag.encode_frame_descriptions(texts)

    first = load(["a", "b"])
    first[:] = 7
    original = np.load
    with monkeypatch.context() as local:
        local.setattr(np, "load", Mock(wraps=original))
        rows = load(["b", "c", "a"])
        assert np.load.call_count == 1
    assert model.encode_text.call_args.args == (["c"],)
    np.testing.assert_array_equal(rows, [[0, 1], [1, 1], [1, 0]])
    model.text_model_name = "changed"
    np.testing.assert_array_equal(load(["a"]), [[2, 2]])


def test_stalled_audio_does_not_block_next_visual_request(tmp_path, monkeypatch):
    second = Event()
    (tmp_path / "a.jpg").touch()
    store = MSTStore(tmp_path)
    rows = store.append_events([dict(event_id=str(i), start_time=i, end_time=i+1,
                                     keyframes=[dict(path="a.jpg", timestamp=i)]) for i in range(2)])

    def transcribe(row):
        assert second.wait(3)
        return [{"text": row["event_id"]}]

    def describe(self, row, folder):
        if row["event_id"] == "1":
            second.set()
        return dict(row, status="refined", version=2, event_caption_refined="object")

    monkeypatch.setattr(MicroEventRefiner, "refine_event", describe)
    with StreamingMemoryBuilder(tmp_path, "test", workers=1, transcribe=transcribe, realtime=True) as runner:
        tasks = [runner._schedule_refinement(row) for row in rows]
        for task in tasks:
            task.result(timeout=5)
    assert [e["transcript"] for e in store.load_archive_events()] == ["0", "1"]


def test_only_changed_support_is_recomputed_without_legacy_reads(tmp_path, monkeypatch):
    import json
    from harnesses.em2mem_online.memory.incremental import semantic_delta as delta

    def merge(version, doc, items):
        path = tmp_path / "graph.jsonl"
        path.write_text(json.dumps(dict(source_doc_id=doc, start_time=30 * (version-1), end_time=30 * version,
                                        new_facts=[["person", "holds", item] for item in items])))
        delta.generate_semantic_delta(session_dir=tmp_path, version=version, graph_delta_path=path, model_name="test")
        memory = json.loads((tmp_path / "em2mem/semantic_root/semantic_memory_test.json").read_text())
        return {f["tail"]: f for f in memory["facts"]}

    first = merge(1, "a", ["apple", "book"])
    monkeypatch.setattr(delta, "_support_documents", Mock(side_effect=AssertionError("unneeded legacy read")))
    update = Mock(wraps=delta._update_support_metadata)
    monkeypatch.setattr(delta, "_update_support_metadata", update)
    second = merge(2, "b", ["apple"])
    assert update.call_count == 1
    assert second["book"] == first["book"]
    assert second["apple"]["support_docs"] == ["a", "b"]
    third = merge(3, "a", [])
    assert set(third) == {"apple"} and third["apple"]["support_docs"] == ["b"]
    assert third["apple"]["first_seen"]["start_time"] == "00003000"


def test_competitive_earlier_capture_survives_a_late_peak():
    from harnesses.em2mem_online.query.frame_index import FrameIndex

    docs = ["weak", "first", "second", "third", "last", "other", "other", "other", "other", "other"]
    scores = np.array([[.31, 0], [.52, 0], [0, .61], [.57, 0], [.62, 0],
                       [.11, 0], [.12, 0], [.13, 0], [.14, 0], [.15, 0]])
    index = FrameIndex(tuple((doc, str(i)) for i, doc in enumerate(docs)), scores)
    order = {doc: i for i, doc in enumerate(docs)}
    assert index.comparison_docs(np.eye(2), order) == {"first", "second"}
    frames = [dict(path=str(i), timestamp=i, source="M_lt", evidence_id=doc) for i, doc in enumerate(docs)]
    events = [dict(evidence_id=k, start_time=0, end_time=20) for k in order]
    chosen = index.choose(np.eye(2), frames, events, lambda p: True)
    assert {f["evidence_id"] for f in chosen} == {"first", "last", "second"}


def test_chronological_prompt_keeps_both_subjects_before_truncation(tmp_path):
    from harnesses.em2mem_online.query.evidence_packer import EvidencePacker

    anchors = [dict(path=f"{t}.jpg", timestamp=t, evidence_id="a", source="M_lt") for t in [12, 6, 2, 7]]
    for a in anchors:
        (tmp_path / a["path"]).touch()
    frame_index = Mock()
    frame_index.choose.return_value = anchors
    result = EvidencePacker(tmp_path).pack("Which came first, a book or a pen?",
        dict(use_image_evidence=True, max_image_evidence=2),
        dict(frame_index=frame_index, comparison_vectors=np.eye(2), final_evidence=[
            dict(evidence_id="a", source_memory="M_lt", start_time=0, end_time=30)]))
    assert result["selected_image_paths_for_mllm"] == ["6.jpg", "12.jpg"]


@pytest.mark.parametrize("budget, expected", [(2, [10, 40]), (6, [8, 10, 12, 38, 40, 42])])
def test_action_windows_keep_center_and_both_sides_within_budget(tmp_path, budget, expected):
    from harnesses.em2mem_online.query.evidence_packer import EvidencePacker
    from harnesses.em2mem_online.reasoning.query_constraints import parse_query_constraints

    question = "第10秒左右和第40秒左右各在演示什么动作？"
    events = []
    for center in (10, 40):
        frames = []
        for ts in [center, center + .5, center - .5, center - 2, center + 2]:
            path = f"capture_{ts}.jpg"
            (tmp_path / path).touch()
            frames.append(dict(timestamp=ts, path=path))
        events.append(dict(evidence_id=str(center), source_memory="M_lt", start_time=center-10,
                           end_time=center+20, evidence_frames=frames))
    result = EvidencePacker(tmp_path).pack(
        question, dict(use_image_evidence=True, max_image_evidence=budget,
                       query_constraints=parse_query_constraints(question, latest=60)),
        dict(final_evidence=events))
    selected = result["selected_image_paths_for_mllm"]
    # Priority for budget allocation and ordering for visual inspection differ.
    assert [f["path"] for f in result["selected_evidence_frames"][:2]] == ["capture_10.jpg", "capture_40.jpg"]
    assert selected == [f"capture_{t}.jpg" for t in expected]
