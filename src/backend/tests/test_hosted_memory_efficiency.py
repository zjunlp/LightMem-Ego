"""Offline checks for the hosted long-term path. No live API or GPU required."""
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from em2mem.embedding.openai_embedding import OpenAITextEmbeddingModel
from harnesses.em2mem_online.query.long_term_io import summarize_semantic_facts
from harnesses.em2mem_online.reasoning.llm_config import reasoning_options


def test_hosted_model_skips_unsupported_reasoning_parameter(monkeypatch):
    monkeypatch.setenv("EM2MEM_OPENAI_DISABLE_REASONING", "0")
    monkeypatch.setenv("EM2MEM_CHAT_REASONING_EFFORT", "low")
    for name in ("gpt-4.1-mini", "openai/gpt-4o"):
        assert reasoning_options(name, local=False) == {}
    assert reasoning_options("gpt-5", local=False) == {"reasoning_effort": "low"}
    assert reasoning_options("gpt-5", local=True) == {}


def test_hosted_vectors_restore_order_and_reject_invalid_batches():
    model = OpenAITextEmbeddingModel.__new__(OpenAITextEmbeddingModel)
    model.model_name = "test"
    model.client = Mock()
    create = model.client.embeddings.create
    first = SimpleNamespace(index=0, embedding=[1., 0.])
    second = SimpleNamespace(index=1, embedding=[0., 1.])
    create.return_value.data = [second, first]
    np.testing.assert_array_equal(model.encode_text(["one", "two"], batch_size=2), np.eye(2))
    create.return_value.data = [first, first]
    with pytest.raises(ValueError, match="indices"):
        model.encode_text(["one", "two"], batch_size=2)
    create.return_value.data = [SimpleNamespace(index=0, embedding=[float("nan")])]
    with pytest.raises(ValueError, match="matrix"):
        model.encode_text("one")


def test_windows_share_vectors_and_reload_without_an_api_call(tmp_path):
    from retrieval_source_helpers import EPISODIC

    rag = EPISODIC.EpisodicMemoryRAG.__new__(EPISODIC.EpisodicMemoryRAG)
    rag.embedding_model = SimpleNamespace(text_model_name="hosted", dimension=2)
    rag.dense_cache_dir = str(tmp_path)
    rag._encode_texts = Mock(return_value=np.eye(2))
    documents = {"30sec": ["a", "a"], "3min": ["b", "a"], "1h": ["b"]}
    first = rag._encode_document_groups(documents, force_rebuild=False)
    assert rag._encode_texts.call_args.args[0] == ["a", "b"]
    np.testing.assert_array_equal(first["3min"], [[0., 1.], [1., 0.]])
    second = rag._encode_document_groups(documents, force_rebuild=False)
    for level in documents:
        np.testing.assert_array_equal(first[level], second[level])
    assert rag._encode_texts.call_count == 1


def test_hosted_cold_index_overlaps_only_immutable_vectors():
    from em2mem.memory import EM2Memory

    memory = EM2Memory.__new__(EM2Memory)
    memory.embedding_model = SimpleNamespace(text_backend="openai")
    caller = threading.get_ident()
    barrier = threading.Barrier(2, timeout=5)
    indexed = []

    def documents(force_rebuild):
        assert not force_rebuild and threading.get_ident() != caller
        barrier.wait()

    def semantic(cutoff):
        barrier.wait()
        indexed.append((threading.get_ident(), cutoff))

    def select(cutoff):
        indexed.append((threading.get_ident(), cutoff))

    memory.semantic_memory = SimpleNamespace(index=semantic)
    memory.episodic_memory = SimpleNamespace(dense_index_built=False, build_dense_index=documents, index=select)
    memory.visual_memory = SimpleNamespace(index=select)
    memory.index(100003000)
    assert indexed == [(caller, 100003000)] * 3


def test_summary_matches_fact_order_in_a_single_pass():
    entries = (SimpleNamespace(id=key, triple=("a", "b", key)) for key in ["first", "second"])
    semantic = SimpleNamespace(indexed_entries=entries, get_support_event_ids=lambda entry, limit: [entry.id])
    results = summarize_semantic_facts(SimpleNamespace(semantic_memory=semantic), ["second", "missing", "first"])
    assert [r["support_event_ids"] for r in results] == [["second"], ["first"]]


def test_multiscale_failure_does_not_publish_partial_plans(tmp_path, monkeypatch):
    from harnesses.em2mem_online.memory.incremental import incremental_store as module

    def fail_one(rebuilt, captions, level):
        if level == "1h":
            raise RuntimeError("rewrite failed")

    appender = SimpleNamespace(session_id="test", session_dir=tmp_path,
                               layout=SimpleNamespace(caption_root=tmp_path),
                               _maybe_rewrite_dirty_windows_with_llm=fail_one)
    monkeypatch.setenv("EM2MEM_MULTISCALE_WORKERS", "2")
    monkeypatch.setattr(module, "infer_multiscale_levels", lambda _: {"3min": 180, "1h": 3600})
    monkeypatch.setattr(module, "build_multiscale_caption_items", lambda *args, **kwargs: [{"start": 0}])
    dirty = [{"level": "3min", "window_id": "3min_000000_000180"},
             {"level": "1h", "window_id": "1h_000000_003600"}]
    with pytest.raises(RuntimeError, match="rewrite failed"):
        module.IncrementalMemoryAppender._update_dirty_multiscale(appender, [], dirty)
    assert not list(tmp_path.glob("*.json"))
