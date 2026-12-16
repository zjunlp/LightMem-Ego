"""Regression checks for resource reuse, isolation and the JSONL compatibility path."""
import asyncio
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from threading import Event
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import numpy as np
import pytest

from config_values import env_bool, env_int, first_value
from harnesses.em2mem_online.memory.short_term import MSTStore, MSTRetriever
from harnesses.em2mem_online.memory.short_term.semantic_index import ShortTermSemanticIndex
from harnesses.em2mem_online.model_context import QueryModel, query_model
from harnesses.em2mem_online.model_policy import query_model_for, worker_model
from settings import PlatformSettings


def row(i, **fields):
    return {"event_id": f"e{i}", "start_time": i, "end_time": i + 1,
            "status": "refined", "event_caption_refined": f"green phone {i}",
            "keyframes": [{"path": f"{i}.jpg"}], **fields}


def test_config_fallback_and_scope(monkeypatch, tmp_path):
    monkeypatch.setenv("F1", " ")
    monkeypatch.setenv("F2", "9")
    assert first_value("F1", "F2") == "9"
    assert env_int("F1", 1, "F2") == 9
    assert not env_bool("F1", True)
    monkeypatch.setenv("EM2MEM_MEMORY_MODEL", "worker")
    monkeypatch.setenv("EM2MEM_QUERY_RESPOND_MODEL", "server")
    monkeypatch.setenv("OPENAI_API_KEY", "redacted-value")
    monkeypatch.setenv("LIGHTMEM_PUBLIC_PLAYGROUND", "1")
    monkeypatch.setenv("LIGHTMEM_ENABLE_CHAT_API", "1")
    cfg = PlatformSettings.load(db_path=tmp_path / "db")
    assert "redacted-value" not in repr(cfg)
    assert cfg.playground.enabled and not cfg.enable_chat_api
    assert "gpt-4o-mini" not in cfg.playground.permitted_models("streamharness")
    token = query_model.set(QueryModel("scoped", "session-key", "https://example.invalid"))
    try:
        assert query_model_for("long_term") == "scoped"
        assert worker_model("memory") == "worker"
    finally:
        query_model.reset(token)
    assert query_model_for("long_term") == "server"


def test_clients_and_engines_are_private_and_released():
    a = QueryModel("one", "key-1", "https://example.invalid")
    b = QueryModel("one", "key-2", "https://example.invalid")
    factory = Mock(side_effect=lambda **kwargs: SimpleNamespace(
        model=SimpleNamespace(sync_client=Mock(), async_client=AsyncMock()), kwargs=kwargs))
    client = a.answer_client(factory, 2)
    assert a.answer_client(factory, 2) is client
    assert b.answer_client(factory, 2) is not client
    assert factory.call_count == 2
    assert a.engine_cache is not b.engine_cache
    engine = Mock(last_accessed_at=time.time())
    engine.needs_reload.return_value = False
    loader = Mock(return_value=engine)
    for _ in range(2):
        with a.engine_cache.borrow("session", loader) as (loaded, _, _):
            assert loaded is engine
    loader.assert_called_once()
    asyncio.run(a.close())
    engine.close.assert_called_once()
    client.model.sync_client.close.assert_called_once()
    client.model.async_client.close.assert_awaited_once()
    asyncio.run(b.close())


def test_append_order_upsert_and_window_eviction(tmp_path):
    store = MSTStore(tmp_path, max_events=2)
    store.append_events([row(1), row(2)])
    generation = store.archive_events_path.stat().st_ino
    MSTStore(tmp_path, max_events=2).append_events([row(3, needs_refine=True)])
    assert store.archive_events_path.stat().st_ino == generation
    assert store.get_archive_state()["needs_refine_count"] == 1
    assert [e["event_id"] for e in store.load_events()] == ["e2", "e3"]
    store.append_events([row(0)])
    store.append_events([row(5, event_id="e1")])
    assert [e["event_id"] for e in store.load_archive_events()] == ["e0", "e2", "e3", "e1"]
    assert store.get_archive_state()["archive_time_span"] == [0, 6]
    limited = MSTStore(tmp_path, archive_max_events=2)
    limited.append_events([row(6)])
    assert [e["event_id"] for e in limited.load_archive_events()] == ["e1", "e6"]


def test_cached_snapshots_do_not_leak_mutations_and_reset_invalidates(tmp_path):
    store = MSTStore(tmp_path)
    data = row(1)
    incoming = store.append_events([data])
    assert store.get_recent_events(0) == []
    retrieved = MSTRetriever(store)
    for copy in [incoming, store.load_events(), store.get_recent_events(1),
                 store.load_archive_events(), retrieved.search("phone"), retrieved.events]:
        copy[0]["keyframes"][0]["path"] = "mutated"
    assert retrieved.search("phone")[0]["keyframes"][0]["path"] == "1.jpg"
    assert store.load_archive_events()[0]["keyframes"][0]["path"] == "1.jpg"
    store.clear(clear_archive=True)
    store.append_events([row(2, event_caption_refined="另一段记忆")])
    assert retrieved.search("phone")[0]["event_id"] == "e2"


def test_external_writer_replacement_and_partial_tail(tmp_path):
    store = MSTStore(tmp_path)
    store.append_events([row(0)])
    retriever = MSTRetriever(store)
    assert retriever.search("phone")[0]["event_id"] == "e0"
    subprocess.run([sys.executable, "-c", """
from pathlib import Path
import sys
from harnesses.em2mem_online.memory.short_term import MSTStore
store = MSTStore(Path(sys.argv[1]))
store.append_events([dict(event_id="external", start_time=2, end_time=3,
                          event_caption_refined="purple notebook")])
""", str(tmp_path)], env={**os.environ, "PYTHONPATH": str(Path(__file__).resolve().parents[1])}, check=True)
    assert retriever.search("purple notebook")[0]["event_id"] == "external"
    with store.archive_events_path.open("ab") as output:
        output.write(b'{"truncated":')
    store.append_events([row(4)])
    rows = [json.loads(line) for line in store.archive_events_path.read_text().splitlines()]
    assert [e["event_id"] for e in rows] == ["e0", "external", "e4"]


def test_failed_archive_sync_does_not_publish_incomplete_row(tmp_path, monkeypatch):
    store = MSTStore(tmp_path)
    store.append_events([row(0)])
    sync = os.fsync
    calls = 0

    def fail_once(fd):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("simulated sync failure")
        sync(fd)

    monkeypatch.setattr(os, "fsync", fail_once)
    store.append_events([row(1)])
    assert store.get_state()["pending_archive_event_ids"] == ["e1"]
    assert len(store.load_events()) == 2
    assert len(store.load_archive_events()) == 1
    store.append_events([row(2)])
    assert store.get_state()["pending_archive_event_ids"] == ["e1"]
    store.append_events([row(1)])
    assert store.get_state()["pending_archive_event_ids"] == []
    assert len(store.load_archive_events()) == 3


def test_checkpoints_are_independent_of_encoding_batches(tmp_path, monkeypatch):
    monkeypatch.setenv("EM2MEM_MST_EMBED_BATCH_SIZE", "2")
    monkeypatch.setenv("EM2MEM_MST_INDEX_CHECKPOINT", "8")
    encoder = SimpleNamespace(encode_text=lambda texts, **_: np.ones((len(texts), 4)))
    index = ShortTermSemanticIndex(tmp_path, encoder, namespace="small")
    original = index._write
    sizes = []

    def publish(vectors):
        original(vectors)
        sizes.append(len(vectors))

    monkeypatch.setattr(index, "_write", publish)
    events = [row(i) for i in range(13)]
    index.build(events)
    index.build(events)
    assert sizes == [2, 10, 13]
    assert len(index.scores("query", events)) == 13
    assert len(ShortTermSemanticIndex(tmp_path, encoder, namespace="small").scores("query", events)) == 13


def test_checkpoint_survives_interrupted_embedding(tmp_path, monkeypatch):
    monkeypatch.setenv("EM2MEM_MST_EMBED_BATCH_SIZE", "2")
    encoder = Mock()
    encoder.encode_text.side_effect = [np.ones((2, 4)), RuntimeError("unavailable"), np.ones((2, 4))]
    index = ShortTermSemanticIndex(tmp_path, encoder, namespace="resume")
    events = [row(i) for i in range(4)]
    with pytest.raises(RuntimeError):
        index.build(events)
    assert index.build(events)["encoded"] == 2


@pytest.mark.asyncio
async def test_stop_waits_for_cancelled_query_thread(tmp_path, monkeypatch):
    from harnesses.em2mem_online import runtime

    entered, finish = Event(), Event()

    def blocking_answer(*args):
        entered.set()
        assert finish.wait(5)

    monkeypatch.setattr(runtime, "ask", blocking_answer)
    session = runtime.EM2MemOnlineRuntime(dict(session_id="test", sessions_root=tmp_path,
                                             model_id="mock-vlm", model_provider="mock"))
    await session.start()
    session.model = AsyncMock()
    request = asyncio.create_task(session.query(None))
    try:
        assert await asyncio.to_thread(entered.wait, 3)
        request.cancel()
        closing = asyncio.create_task(session.stop())
        await asyncio.sleep(0)
        assert session.querying.locked()
        session.model.close.assert_not_awaited()
    finally:
        finish.set()
    with pytest.raises(asyncio.CancelledError):
        await request
    await closing
    session.model.close.assert_awaited_once()


def test_workers_and_api_share_defaults(tmp_path, monkeypatch):
    import settings

    for key in ("LIGHTMEM_MEDIA_ROOT", "EM2MEM_CORS_ORIGINS"):
        monkeypatch.delenv(key, raising=False)
    defaults = {"storage": {"media_root": str(tmp_path / "events")},
                "cors_origins": ["https://demo.invalid"], "platform_extra_origins": ["http://localhost:8080"]}
    monkeypatch.setattr(settings, "_worker_defaults", lambda: defaults)
    monkeypatch.setattr(settings, "_load_yaml", lambda path: {"app": defaults})
    platform = PlatformSettings.load()
    assert settings.sessions_root() == platform.media_root == tmp_path / "events"
    assert settings.cors_origins() == defaults["cors_origins"]
    assert platform.cors_origins == ["https://demo.invalid", "http://localhost:8080"]
    monkeypatch.setenv("EM2MEM_CORS_ORIGINS", "https://another.invalid, ")
    monkeypatch.setenv("LIGHTMEM_MEDIA_ROOT", str(tmp_path / "other"))
    assert settings.sessions_root() == PlatformSettings.load().media_root == tmp_path / "other"
    assert settings.cors_origins() == PlatformSettings.load().cors_origins == ["https://another.invalid"]


def test_semantic_ranking_uses_vertex_positions_and_stable_ties(monkeypatch):
    from retrieval_source_helpers import SEMANTIC

    memory = SEMANTIC.SemanticMemory.__new__(SEMANTIC.SemanticMemory)
    memory.indexed_entries = [SimpleNamespace(id=i, confidence=1) for i in range(3)]
    memory.embeddings = SimpleNamespace(device="cpu")
    memory._get_query_embedding = lambda _: [1.0]
    scores = Mock()
    scores.detach.return_value.cpu.return_value.tolist.return_value = [0.8, 0.8, 0.6]
    monkeypatch.setattr(SEMANTIC, "F", SimpleNamespace(cosine_similarity=lambda *a, **kw: scores), raising=False)
    positions = Mock()
    positions.cpu.return_value.tolist.return_value = [0, 1, 2]
    monkeypatch.setattr(SEMANTIC, "torch", SimpleNamespace(
        tensor=Mock(), float32=float, topk=lambda *args: (None, positions)))
    assert [e.id for e in memory.retrieve("phone", 2, False)] == [0, 1]
    graph = Mock()
    graph.es.attributes.return_value = []
    graph.personalized_pagerank.return_value = [0.8, 0.0, 0.2]
    memory.graph = graph
    memory.triple_to_entities = {0: ("desk", ""), 1: ("desk", ""), 2: ("phone", "")}
    memory.entity_to_vertex = {"desk": 2, "phone": 0, "other": 1}
    assert [e.id for e in memory.retrieve("phone", 2, False)] == [2, 0]
    assert graph.personalized_pagerank.call_args.kwargs["reset"] == [0.5, 0.0, 0.5]


def test_full_snapshots_share_lexical_features_but_filtered_queries_do_not(tmp_path):
    store = MSTStore(tmp_path)
    store.append_events([row(1), row(42)])
    a, b = MSTRetriever(store), MSTRetriever(store)
    a.search("phone")
    b.search("背包")
    assert a._bm25_corpus is b._bm25_corpus
    b.search("phone", cache_context={"query_constraints": {"time_range": [0, 5]}})
    assert a._bm25_corpus is not b._bm25_corpus
    assert len(b._bm25_corpus.lengths) == 1
    store.append_events([row(44)])
    b.search("phone")
    assert len(b._bm25_corpus.lengths) == 3
    assert len(a._bm25_corpus.lengths) == 2
