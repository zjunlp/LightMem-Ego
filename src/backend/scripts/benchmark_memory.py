"""Offline storage & retrieval microbenchmark. Run with PYTHONPATH=src/backend."""
import argparse
import asyncio
import hashlib
import json
import os
import random
from itertools import product
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter_ns


def event(i):
    object_name = ("phone", "背包", "notebook", "sunglasses")[i % 4]
    return {"event_id": f"e{i:08}", "start_time": i, "end_time": i + 1,
            "event_caption_refined": f"Put the {object_name} on desk {i % 17}",
            "status": "refined", "keyframes": [{"timestamp": i, "path": f"frames/{i}.jpg"}]}


async def runtime_benchmark(root, size, repeats):
    """Runtime cost including thread dispatch, M_cur + M_st and QA history."""
    from contracts.harness import QueryRequest
    from contracts.source import Observation
    from harnesses.em2mem_online.runtime import EM2MemOnlineRuntime

    runtime = EM2MemOnlineRuntime(dict(session_id="bench", sessions_root=root / "sessions",
                                      model_id="mock-vlm", model_provider="mock"))
    await runtime.start()

    async def drain():
        async for _ in runtime.events():
            pass

    pump = asyncio.create_task(drain())
    writes, reads = [], []
    try:
        runtime.pipeline.short.append_events([event(i) for i in range(size)])
        # Align the replay clock with already committed events.
        runtime.pipeline.origins["browser", "device_monotonic"] = 0
        for i in range(size, size + repeats):
            obs = Observation("bench", "browser", "text", "text", i, (i+2)*10**9, payload_text=f"note {i}")
            start = perf_counter_ns()
            ack = await runtime.ingest(obs)
            writes.append((perf_counter_ns() - start) / 1e6)
            assert ack.accepted
            start = perf_counter_ns()
            turn = await runtime.query(QueryRequest("Recall recent notes", "bench", max_evidence=6))
            reads.append((perf_counter_ns() - start) / 1e6)
            assert turn.evidence[0]["content"] == obs.payload_text
    finally:
        await runtime.stop()
        await pump
    return {"runtime_note": round(median(writes), 3), "runtime_mock_qa": round(median(reads), 3)}


def benchmark(root, size, repeats):
    import numpy as np

    from harnesses.em2mem_online.memory.short_term import MSTStore, MSTRetriever
    from harnesses.em2mem_online.memory.current.mcur_store import MCurStore
    from harnesses.em2mem_online.memory.short_term.semantic_index import ShortTermSemanticIndex

    class OfflineEncoder:
        def encode_text(self, texts, **kwargs):
            return np.ones((len(texts), 128), dtype=np.float32)

    timings = {}

    def measure(name, operation, count=repeats):
        samples = []
        for _ in range(count):
            start = perf_counter_ns()
            result = operation()
            samples.append((perf_counter_ns() - start) / 1e6)
        timings[name] = round(median(samples), 3)
        return result

    current = MCurStore(root)
    store = MSTStore(root, recent_window_seconds=size * 2, max_events=min(1000, size))
    store.append_events([event(i) for i in range(size)])
    cursor = iter(range(size, size + repeats + 1))
    measure("append", lambda: store.append_events([event(next(cursor))]))
    measure("recent_8", lambda: store.get_recent_events(8))
    old = store.get_recent_events(1)[0]
    measure("unchanged_update", lambda: store.update_events([old]))
    retriever = MSTRetriever(store)
    question = "Where did I put the phone?"
    measure("first_search", lambda: retriever.search(question, top_k=8), 1)
    measure("warm_search", lambda: retriever.search(question, top_k=8))
    measure("new_retriever", lambda: store.search_events(question, top_k=8))
    index = ShortTermSemanticIndex(root, OfflineEncoder(), namespace="bench")
    active = store.load_events()
    measure("index_build", lambda: index.build(active), 1)
    measure("index_no_change", lambda: index.build(active))
    measure("dense_scores", lambda: index.scores(question, active))
    for i in range(30):
        current.update_from_chunk({"end_time": i}, [{"timestamp": i, "path": f"{i}.jpg", "diff_score": 0.1}], [])
    measure("current_note", lambda: current.update_from_chunk({"end_time": 30}, [], [{"start": 30, "end": 30, "text": "Note"}]))
    assert len(store.load_archive_events()) == size + repeats
    queries = [question, "刚才背包在哪里", "总结一下", "how many phones", "第20秒和第45秒有哪些东西？"]
    ranking = [[(hit["event_id"], hit["score"], hit.get("bm25_score"), hit.get("lexical_score"))
                for hit in retriever.search(q, top_k=8)] for q in queries]
    timings.update(asyncio.run(runtime_benchmark(root, size, repeats)))
    return {"size": size, "repeats": repeats, "median_ms": timings,
            "ranking": hashlib.sha256(json.dumps(ranking).encode()).hexdigest()[:16]}


def ranking_audit(root):
    """Exercise both tiers, time ranges, follow-up context and dense/lexical fusion."""
    from harnesses.em2mem_online.memory.short_term import MSTStore, MSTRetriever

    class OfflineScores:
        last_search = {"status": "ready"}

        def prepare(self, events):
            pass

        def scores(self, question, events):
            return {row["event_id"]: int(row["event_id"][1:]) % 9 * 0.1 for row in events}

    rng = random.Random(42)
    captions = ["phone in a bag", "green apple", "书包在椅子上", "笔记本和手机", "phone on the desk", ""]
    rows = [
        dict(event_id=f"e{i}", start_time=i, end_time=i + 1, event_caption_refined=rng.choice(captions),
             status="refined", diff_score=rng.random())
        for i in range(150)
    ]
    rng.shuffle(rows)
    store = MSTStore(root, max_events=100)
    store.append_events(rows)
    questions = ["Where did I put the phone?", "书包放哪了", "what happened 2 minutes ago?", "概括一下刚才发生的事",
                 "第三十秒和第七十秒", "how many apples", "What is happening now?", "notebook", "phone", "apple"]
    contexts = [
        {},
        dict(referenced_entities=[{"name": "green"}], referenced_time_ranges=[{"start": 82, "end": 97}],
             confidence=0.9, temporal_relation="same_time", is_followup=True),
        {"query_constraints": {"time_range": [70, 98]}},
    ]
    fields = ("event_id", "score", "bm25_score", "lexical_score", "semantic_score", "cache_score")
    results = []
    for index in (None, OfflineScores()):
        retriever = MSTRetriever(store, semantic_index=index)
        for question, archive, context, k in product(questions, (True, False), contexts, (1, 5, 15)):
            hits = retriever.search(question, top_k=k, include_archive=archive, cache_context=context)
            results.append([[hit.get(key) for key in fields] for hit in hits])
    return {"cases": len(results), "ranking": hashlib.sha256(json.dumps(results).encode()).hexdigest()[:16]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", type=int, default=1000)
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--temp-root", type=Path)
    parser.add_argument("--audit", action="store_true", help="Run deterministic ranking comparisons instead of timing")
    args = parser.parse_args()
    if args.size < 1 or args.repeats < 1:
        parser.error("size and repeats must be positive")
    os.environ["EM2MEM_MST_SEMANTIC_ENABLED"] = "0"
    os.environ["EM2MEM_MST_EMBED_BATCH_SIZE"] = "2"
    os.environ["EM2MEM_FRAME_STREAM_ENABLE_MST"] = "0"
    with TemporaryDirectory(dir=args.temp_root) as folder:
        root = Path(folder) / "example"
        result = ranking_audit(root) if args.audit else benchmark(root, args.size, args.repeats)
        print(json.dumps(result, indent=2))
