"""Exercise published artifact lookup without a model server or model weights."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from online_preprocess.io_utils import write_json_atomic
from online_query import query_engine as engine
from em2mem.memory.utils import QAResult


@pytest.fixture
def session(tmp_path, monkeypatch):
    for name in ("EM2MEM_QUERY_RETRIEVER_MODEL", "EM2MEM_QUERY_RESPOND_MODEL", "EM2MEM_RESPOND_MODEL",
                 "EM2MEM_QUERY_LLM_MODEL", "OPENAI_MODEL", "EM2MEM_MEMORY_MODEL", "EM2MEM_SKIP_EPISODIC_SIDECAR"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("EM2MEM_QUERY_STRICT_LOAD_ONLY", "0")
    root = tmp_path / "s"
    event = dict(doc_id="d1", text="Keys on the seat.", start_time="00000000",
                 end_time="00003000", date="DAY1", keyframe_paths=["kf_000005.jpg"])
    write_json_atomic(root / "captions/s_30sec.json", [event])
    (root / event["keyframe_paths"][0]).touch()
    memory = Mock(embedding_model=None)
    memory.episodic_memory.captions = {}
    memory.episodic_memory.get_caption_by_doc_id.return_value = SimpleNamespace(**event)
    memory.episodic_memory.get_parent_caption.return_value = None
    memory.visual_memory.get_clip_by_doc_id.return_value = SimpleNamespace(**event)
    memory.answer.return_value = QAResult("Where are the keys?", "", [], [], 0, selected_doc_ids=["d1"])
    llm = Mock()
    monkeypatch.setattr(engine, "_em2mem_classes", lambda *_: (object, llm, object, Mock(return_value=memory), str))
    config = {
        "status": "memory_ready", "memory_version": 1,
        "query_rag_args": {"episodic_caption_root": "captions", "episodic_sidecar_root": "sidecars",
                           "semantic_root": "semantic", "visual_root": "visual"},
    }

    def load():
        write_json_atomic(root / "em2mem/memory_config.json", config)
        return engine.load_query_engine("s", tmp_path)

    return SimpleNamespace(root=root, memory=memory, llm=llm, config=config, load=load, event=event)


@pytest.mark.parametrize("override", [None, "gpt-5.4"])
def test_query_models_do_not_redirect_published_artifacts(session, monkeypatch, override):
    session.config["query_rag_args"].update(retriever_model="gpt-5-mini", respond_model="gpt-4o-mini")
    monkeypatch.setenv("EM2MEM_MEMORY_MODEL", "gpt-5.4")
    if override:
        monkeypatch.setenv("EM2MEM_QUERY_RETRIEVER_MODEL", override)
        monkeypatch.setenv("EM2MEM_QUERY_RESPOND_MODEL", override)
    triplets = session.root / "sidecars/30s/episodic_triplets_30s_gpt-5-mini.json"
    graph = session.root / "sidecars/30s/episodic_graph_30s_gpt-5-mini.json"
    write_json_atomic(triplets, {})
    write_json_atomic(graph, {})
    write_json_atomic(session.root / "semantic/semantic_memory_gpt-5-mini.json", ["published"])
    write_json_atomic(session.root / "semantic/semantic_memory_gpt-5.4.json", ["obsolete"])
    session.load()
    assert [c.kwargs["model_name"] for c in session.llm.call_args_list] == [
        override or "gpt-5-mini", override or "gpt-4o-mini"
    ]
    session.memory.load_episodic_sidecar.assert_called_once_with(
        triplet_files={"30sec": str(triplets)}, graph_files={"30sec": str(graph)}
    )
    session.memory.load_semantic_triples.assert_called_once_with(data=["published"])


def test_legacy_session_uses_configured_retriever_for_sidecars(session, monkeypatch):
    monkeypatch.setenv("EM2MEM_QUERY_RETRIEVER_MODEL", "gpt-5-mini")
    graph = session.root / "sidecars/30s/episodic_graph_30s_gpt-5-mini.json"
    write_json_atomic(graph, {})
    session.load()
    session.memory.load_episodic_sidecar.assert_called_once_with(triplet_files={}, graph_files={"30sec": str(graph)})


@pytest.fixture
def indexed_session(session):
    session.config.update(visual_embedding_ready=True, visual_faiss_path="visual/index.faiss",
                          visual_items_path="visual/items.jsonl", visual_id_mapping_path="visual/mapping.json")
    (session.root / "visual").mkdir()
    write_json_atomic(session.root / "visual/mapping.json", {"row_to_visual_id": {"0": "v1"}})
    for name in ("visual_embeddings.pkl", "index.faiss", "items.jsonl"):
        (session.root / "visual" / name).touch()
    return session


@pytest.mark.parametrize("stored,worker,mode", [
    ("mock", "remote", "hybrid"), (None, "mock", "visual_only"), ("remote", "mock", "hybrid"),
])
def test_mock_vectors_are_ignored_but_keyframes_are_retained(indexed_session, monkeypatch, stored, worker, mode):
    session = indexed_session
    monkeypatch.setenv("EM2MEM_VISUAL_BACKEND", worker)
    if stored:
        session.config["visual_embedding_backend"] = stored
    monkeypatch.setattr(engine, "load_visual_index", lambda *_: pytest.fail("loaded a mock index"))
    loaded = session.load()
    assert not loaded.visual_ready
    session.memory.load_visual_clips.assert_called_once_with(embeddings_path=None, clips_data=[session.event])

    generation = Mock(return_value=QAResult("Where are the keys?", "On the seat.", [], [], 0))
    monkeypatch.setattr(loaded, "_generate_answer_from_evidence", generation)
    result = loaded.query("Where are the keys?", use_current=False, use_short_term=False,
                          use_long_term=True, retrieval_mode=mode, use_interaction_cache=False)
    assert result["visual_fallback"] and not result["visual_results"] and not result["fused_results"]
    assert result["text_results"][0]["caption"] == session.event["text"]
    assert generation.call_args.kwargs["selected_image_paths"] == session.event["keyframe_paths"]


def test_real_visual_index_remains_available(indexed_session, monkeypatch):
    monkeypatch.setenv("EM2MEM_VISUAL_BACKEND", "remote")
    index = Mock()
    monkeypatch.setattr(engine, "load_visual_index", lambda _: index)
    loaded = indexed_session.load()
    assert loaded.visual_ready and loaded.visual_index is index
    assert loaded.em2mem_memory.load_visual_clips.call_args.kwargs["embeddings_path"] == str(
        indexed_session.root / "visual/visual_embeddings.pkl"
    )
