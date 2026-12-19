import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
from PIL import Image

from harnesses.em2mem_online.memory.short_term import MSTStore, visual_delta
from harnesses.em2mem_online.memory.short_term.micro_event_refiner import MicroEventRefiner
from harnesses.em2mem_online.memory.stream_builder import StreamingMemoryBuilder
from harnesses.em2mem_online.query.evidence_packer import EvidencePacker
from harnesses.em2mem_online.query.frame_index import FrameIndex, index_with_frames
from harnesses.em2mem_online.reasoning.query_constraints import parse_query_constraints
from harnesses.em2mem_online.streaming.transcript_backfill import TranscriptBackfiller
from scripts.refine_mst_micro_events import _merge_refine_result, refine_session


def test_indexed_visual_deltas_use_only_valid_local_bindings(tmp_path, monkeypatch):
    monkeypatch.setenv("EM2MEM_TEMPORAL_PACKING", "1")
    frames = [dict(timestamp=t, path=f"private_{t}.jpg") for t in (2.2, 4, 5)]
    for frame in frames:
        Image.new("RGB", (12, 12)).save(tmp_path / frame["path"])
    data = dict(summary="Book opens", objects=["book", "book"], actions=[[2, 3, "person", "opens", "book"],
                [3, 1, "person", "invalid", "book"]], changes=[[2, 2, "book", "state", "shut", "open"]],
                views=[[1, "shut"], [1, "duplicate"], [True, "bool"], [4, "outside"], [3, "open"]])
    refiner = MicroEventRefiner(compact=True, max_images=2)
    create = Mock(return_value=SimpleNamespace(choices=[SimpleNamespace(
        message=SimpleNamespace(content=json.dumps(data)))]))
    refiner._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = refiner.refine_event(dict(transcript="secret speech", keyframes=frames[::-1]), tmp_path)
    assert result["status"] == "refined"
    prompt = str(create.call_args.kwargs["messages"])
    assert "private_" not in prompt and "secret speech" not in prompt and "TOP ID" in prompt
    assert result["refine"]["visual_only"] is True
    assert result["main_actions"] == [dict(time_span=[4, 5], actor="person", action="opens", objects=["book"])]
    assert result["state_changes"][0]["time_span"] == [4, 4]
    assert result["visual_observations"] == [dict(frames[0], description="shut"), dict(frames[2], description="open")]
    with pytest.raises(ValueError):
        visual_delta.expand(dict(summary="invented", views=[[0, "zero"]]), frames)


def test_visual_and_audio_overlap_before_committing(tmp_path, monkeypatch):
    audio, visual = Event(), Event()
    Image.new("RGB", (8, 8)).save(tmp_path / "a.jpg")
    store = MSTStore(tmp_path)
    event, = store.append_events([dict(event_id="a", start_time=0, end_time=5,
                                       keyframes=[dict(path="a.jpg", timestamp=1)])])

    def transcribe(event):
        audio.set()
        assert visual.wait(3)
        return [{"text": "spoken"}]

    def refine(self, row, folder):
        visual.set()
        assert audio.wait(3)
        return dict(row, status="refined", event_caption_refined="visible", version=2)

    monkeypatch.setattr(MicroEventRefiner, "refine_event", refine)
    with StreamingMemoryBuilder(tmp_path, "mock", workers=1, transcribe=transcribe, realtime=True) as builder:
        builder._schedule_refinement(event).result()
    final, = store.load_archive_events()
    assert final["transcript"] == "spoken"
    assert all(word in final["retrieval_text"] for word in ("visible", "spoken"))


def test_duplicate_transcript_does_not_spawn_audio_event_or_trigger_vision(tmp_path):
    store = MSTStore(tmp_path)
    store.append_events([dict(event_id="v", start_time=0, end_time=10, status="refined",
                              event_caption_refined="dog", refine=dict(visual_only=True), merged_to_long_term=True)])
    backfill = TranscriptBackfiller(tmp_path, enqueue_consolidation=False, enqueue_refine=False)
    segments = [dict(start=0, end=4, text="hello")]
    backfill.backfill_segments(segments, reason="audio_chunk_asr")
    first, = store.load_archive_events()
    assert not first["needs_refine"] and first["needs_reconsolidation"]
    assert "hello" in first["retrieval_text"]
    result = backfill.backfill_segments(segments, reason="audio_chunk_asr")
    assert result["backfilled_event_count"] == result["audio_only_event_count"] == 0
    assert store.load_archive_events() == [first]


@pytest.mark.parametrize("visual_only", [True, False])
def test_inflight_transcript_changes_only_invalidate_conditioned_captions(visual_only):
    result = _merge_refine_result({"transcript_version": 1}, dict(transcript_version=2, transcript="new"),
                                  dict(refine=dict(visual_only=visual_only), status="refined"))
    assert result["needs_refine"] is not visual_only
    assert result["transcript"] == "new"


def test_ordered_archive_append_reuses_snapshot_and_preserves_ownership(tmp_path, monkeypatch):
    store = MSTStore(tmp_path)
    store.append_events([dict(event_id="x", start_time=0, end_time=1)])
    old = store._snapshot(archive=True)
    row, = store.append_events([dict(event_id="y", start_time=1, end_time=2, entities=["book"])])
    row["entities"].clear()
    current = store._snapshot(archive=True)
    assert current.rows[0] is old.rows[0]
    assert len(old.rows) == 1 and current.rows[-1]["entities"] == ["book"]
    monkeypatch.setattr(MSTStore, "load_archive_events", Mock(side_effect=AssertionError("full copy")))
    result = refine_session(session_id=tmp_path.name, sessions_root=tmp_path.parent,
                            backend="mock", limit_events=1, event_id="y")
    assert result["refined_event_ids"] == ["y"]
    assert result["pending_ready_window_count"] == 0


def test_closing_window_anchors_latest_image_and_reports_uncovered_windows(tmp_path):
    query = "最后的幻灯片里写了什么？"
    events = [dict(evidence_id="ev", start_time=0, end_time=30, source_memory="M_lt",
                   evidence_frames=[dict(timestamp=t, path=f"{t}.jpg") for t in (26,27,29,30)])]
    for frame in events[0]["evidence_frames"]:
        (tmp_path / frame["path"]).touch()
    def pack(q):
        return EvidencePacker(tmp_path).pack(q, dict(use_image_evidence=True, max_image_evidence=3,
            query_constraints=parse_query_constraints(q, latest=30)), dict(final_evidence=events))
    assert pack(query)["selected_image_paths_for_mllm"][:2] == ["30.jpg", "29.jpg"]
    missing = pack("第10秒和第29秒分别是什么？")
    assert missing["evidence_pack_summary"]["uncovered_image_windows"] == [[10, 10]]
    assert missing["selected_image_paths_for_mllm"] == ["29.jpg"]


def test_earlier_competitive_frame_survives_a_repeated_later_scene():
    index = FrameIndex(tuple((doc, str(i)) for i, doc in enumerate(("a","b","c","c","d","d","e","e"))),
                       np.array([[.88,0],[0,0],[.9,0],[.89,0],[0,.91],[0,.88],[0,0],[0,0]]))
    allowed = dict(a=0, b=1, c=2, d=3, e=4)
    assert index.comparison_docs(np.eye(2), allowed) == {"a","d"}
    assert index.comparison_docs(np.eye(2), {"b":1,"c":2,"d":3,"e":4}) == {"c","d"}
    events = [dict(evidence_id=k, start_time=0, end_time=10) for k in allowed]
    frames = [dict(path=p, timestamp=i, source="M_lt", evidence_id=k) for i,(k,p) in enumerate(index.keys)]
    chosen = index.choose(np.eye(2), frames, events, lambda p: True)
    assert any(f["evidence_id"] == "a" for f in chosen)


def test_preloader_overlaps_frames_with_primary_index(monkeypatch):
    monkeypatch.setenv("EM2MEM_COMPARE_EVENTS", "1")
    monkeypatch.setenv("EM2MEM_FRAME_INDEX", "1")
    primary, frames = Event(), Event()
    memory = Mock()
    memory.embedding_model.text_backend = "openai"
    def encode(values):
        frames.set()
        assert primary.wait(3)
        return np.ones((len(values), 2))
    def index(t):
        primary.set()
        assert frames.wait(3)
    memory.index.side_effect = index
    memory.episodic_memory.encode_frame_descriptions.side_effect = encode
    result = index_with_frames(memory, 10, [dict(doc_id="x", keyframe_captions=[dict(path="p", caption="foo")])])
    assert result.keys == (("x", "p"),)


def test_paired_benchmark_uses_same_pixels_and_reports_usage(tmp_path):
    from scripts.benchmark_image_transport import _measure_event

    frame = dict(path="sample.jpg", timestamp=1)
    Image.new("RGB", (16, 16)).save(tmp_path / frame["path"])
    event = dict(keyframes=[frame], start_time=1, end_time=2, event_id="a")
    inputs = []

    def respond(**kwargs):
        content = kwargs["messages"][-1]["content"]
        inputs.append(content)
        data = (dict(refined_caption="book", visual_observations=[dict(frame, description="book")])
                if "Be concise" in content[0]["text"] else dict(summary="book", views=[[1, "book"]]))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(data)))],
                               usage=SimpleNamespace(completion_tokens=7, prompt_tokens=9))

    client = Mock()
    client.chat.completions.create.side_effect = respond
    for legacy in (True, False):
        result = _measure_event(client, "mock", tmp_path, event, legacy)
        assert result["valid_unique"] == 1 and result["tokens"] == 7 and result["prompt_tokens"] == 9
    assert "Be concise" in inputs[0][0]["text"] and "Be concise" not in inputs[1][0]["text"]
    assert inputs[0][-1] == inputs[1][-1]
