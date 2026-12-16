"""Offline checks for the streaming answer and capture lookup paths."""
import asyncio
import json
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from contracts.harness import QueryRequest, QueryResponse
from harnesses.em2mem_online import runtime
from harnesses.em2mem_online.qa import AnswerDeltas
from harnesses.em2mem_online.query.frame_index import FrameIndex, warm_frame_index
from harnesses.em2mem_online.query.generation import _make_timed_chunk_handler, _llm_stream_with_retries
from harnesses.em2mem_online.query.long_term_evidence import time_anchors
from harnesses.em2mem_online.query.precise_capture import add_precise_captures
from harnesses.em2mem_online.reasoning.query_constraints import parse_query_constraints


def test_unique_time_anchors_obey_cutoff_and_decline_ambiguous_or_audio_queries():
    entries = [SimpleNamespace(doc_id=k, start_time=t, end_time=t+30, timestamp_int=(t,t+30))
               for k,t in (("a",0),("b",30))]
    memory = Mock(episodic_top_k=2)
    memory.embedding_model.text_backend = "openai"
    memory.episodic_memory.captions = {"30sec": entries}
    catalog = {k: {"keyframe_paths": ["capture"]} for k in ("a","b")}

    def lookup(q, cutoff=60):
        return time_anchors(memory, q, parse_query_constraints(q, latest=60), cutoff, catalog)

    question = "第15秒左右和第45秒左右的画面是什么？"
    assert lookup(question).selected_doc_ids == ["a", "b"]
    memory.index.assert_called_once_with(60)
    assert lookup(question, 30) is None
    assert lookup("第30秒的画面是什么？") is None
    assert lookup("第15秒的画面里听到什么？") is None
    assert lookup("整个视频展示了什么？") is None
    assert memory.index.call_count == 1


@pytest.mark.parametrize("accepted,gap,owner,expected", [
    (True, False, True, 2), (False, False, True, 1), (True, True, True, 1), (True, False, False, 1)])
def test_precise_capture_requires_manifest_and_covered_event(tmp_path, accepted, gap, owner, expected):
    path = "stream/frames/frame_000033.jpg"
    (tmp_path / path).parent.mkdir(parents=True)
    (tmp_path / path).touch()
    row = dict(session_id=tmp_path.name if owner else "other", relative_ts_ms=15000,
               event_type="frame_received", metadata={"memory_accepted": accepted, "saved_path": path})
    (tmp_path / "stream/frame_events.jsonl").write_text(json.dumps(row)+"\n{")
    event = dict(start_time=0, end_time=30, source_memory="M_lt",
                 visual_gaps=[{"start": 14, "end": 16}] if gap else [],
                 main_actions=[{"time_span": [13,17]}],
                 evidence_frames=[{"timestamp": 16.5,"path": "stream/frames/frame_000035.jpg"}])
    add_precise_captures(tmp_path, [event], [15])
    assert len(event["evidence_frames"]) == expected


def test_frame_ranking_stays_in_selected_events_and_requires_both_sides():
    frames = [dict(path=str(i), timestamp=i, source="M_lt", evidence_id="a") for i in range(7)]
    events = [dict(evidence_id="a", start_time=1, end_time=6)]
    vectors = np.asarray([[1,0],[0.9,0],[0,0.9],[0,0.2],[0,0],[0,0],[0,0]])
    index = FrameIndex(tuple(("a",str(i)) for i in range(7)),vectors)
    selected = index.choose(np.eye(2), frames, events, lambda _: True)
    assert [f["path"] for f in selected[:2]] == ["1","2"]
    assert index.choose(np.ones((2,2)), frames, events, lambda _: True) == []
    assert index.choose(np.eye(2), frames, events, lambda p: p!="1") == []
    assert index.choose(np.eye(3), frames, events, lambda _: True) == []
    assert index.choose(np.eye(2), frames, [dict(events[0], evidence_id="b")], lambda _: True) == []


def test_frame_index_publication_failure_is_optional():
    engine = Mock(frame_index=None)
    engine.em2mem_memory.embedding_model.text_backend = "openai"
    engine.evidence_by_doc_id = {"x":dict(doc_id="x", keyframe_captions=[dict(path="p", caption="text")])}
    engine.em2mem_memory.episodic_memory.encode_frame_descriptions.side_effect = TimeoutError()
    warm_frame_index(engine)
    assert engine.frame_index is None


def test_retry_replaces_partial_and_spaces_survive(monkeypatch):
    from em2mem.llm.openai_gpt import OpenAIModel

    monkeypatch.setattr("harnesses.em2mem_online.query.generation.time.sleep", lambda _: None)
    model = OpenAIModel.__new__(OpenAIModel)
    delta = SimpleNamespace(content=" world")
    assert model._extract_stream_delta_text(SimpleNamespace(choices=[SimpleNamespace(delta=delta)])) == " world"
    sent = []
    preview = AnswerDeltas(lambda text,reset: sent.append((text,reset)))
    callback, timing = _make_timed_chunk_handler(preview)
    callback(" ")
    assert not sent and timing["stream_first_token_ms"] is None

    def generate(prompt, on_chunk):
        if not sent:
            on_chunk("unfinished")
            raise TimeoutError()
        on_chunk("hello")
        on_chunk(" world")
        return "hello world"

    answer, _ = _llm_stream_with_retries(SimpleNamespace(stream_generate=generate), "", 2, callback)
    preview.flush()
    display = ""
    for text,reset in sent:
        display = text if reset else display + text
    assert display == answer == "hello world"
    assert sent[0] == ("unfinished", False)


@pytest.mark.asyncio
async def test_platform_receives_delta_before_worker_finishes(tmp_path, monkeypatch):
    release = Event()

    def ask(pipeline, records, model, request, send):
        send("first", True)
        assert release.wait(5)
        return QueryResponse(answer="first and last", session_id="test")

    monkeypatch.setattr(runtime, "ask", ask)
    instance = runtime.EM2MemOnlineRuntime(dict(session_id="test", sessions_root=tmp_path,
                                               model_id="mock", model_provider="mock"))
    instance.running = True
    stream = instance.events()
    job = asyncio.create_task(instance.query(QueryRequest("question", "test")))
    try:
        event = await asyncio.wait_for(anext(stream), 3)
        assert event.event_type == "agent.response.delta" and event.payload["text"] == "first"
        assert not job.done()
    finally:
        release.set()
    response = await job
    assert (await anext(stream)).payload["answer"] == response.answer
    await stream.aclose()
