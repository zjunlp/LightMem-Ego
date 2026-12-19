"""CPU-only Linux write benchmark using retained, real window payloads with synthetic IDs."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from em2mem.documents import load_document
from harnesses.em2mem_online.memory.incremental.graph_delta import _merge_active_30s_sidecar
from harnesses.em2mem_online.memory.incremental.semantic_delta import generate_semantic_delta
from harnesses.em2mem_online.memory.incremental.snapshot_manager import SnapshotManager
from harnesses.em2mem_online.memory.long_term.em2mem_layout import Em2MemOnlineLayout
from harnesses.em2mem_online.preprocess.io_utils import write_memory_document


def written():
    return int(
        next(
            line.split()[1]
            for line in Path("/proc/self/io").read_text().splitlines()
            if line.startswith("wchar:")
        )
    )


def retained_bytes(path):
    unique = {}
    for file in path.rglob("*"):
        if file.is_file():
            st = file.stat()
            unique[st.st_dev, st.st_ino] = st.st_size
    return sum(unique.values())


def publish(session, version, captions, sample):
    layout = Em2MemOnlineLayout(session, session.name)
    snapshots = SnapshotManager(session)
    doc = captions[-1]["doc_id"]
    row = dict(
        sample,
        source_doc_id=doc,
        source_episode_id=doc,
        start_time=(version - 1) * 30,
        end_time=version * 30,
        new_facts=[[h, r, f"{t} ({version})"] for h, r, t in sample["new_facts"]],
    )
    graph = session / "graph.jsonl"
    graph.write_text(json.dumps(row))
    start = written()
    clock = perf_counter()
    write_memory_document(layout.caption_30sec_path, captions)
    write_memory_document(layout.visual_evidence_path, captions)
    snapshots.build_fast_snapshot(
        version,
        components={},
        long_term_partial_ready=True,
        long_term_full_ready=False,
        semantic_lagging=True,
        graph_lagging=True,
    )
    _merge_active_30s_sidecar(
        layout=layout,
        model_name="bench",
        caption_30s=captions,
        triplet_map_delta={doc: row["new_facts"]},
        backend="rule",
    )
    generate_semantic_delta(session_dir=session, version=version, graph_delta_path=graph, model_name="bench")
    target = snapshots.build_fast_snapshot(
        version,
        components={},
        long_term_partial_ready=True,
        long_term_full_ready=True,
        semantic_lagging=False,
        graph_lagging=False,
    )
    elapsed = perf_counter() - clock
    return target, dict(version=version, bytes=written() - start, ms=round(elapsed * 1000, 2))


def canonical(root):
    payload = {}
    for folder in ["caption_root", "visual_root", "sidecar_root", "semantic_root"]:
        for path in (root / folder).rglob("*.json"):
            value = load_document(path)
            if isinstance(value, dict):
                value.pop("updated_at", None)
                for fact in value.get("facts", []):
                    fact.pop("created_at", None)
                    fact.pop("consolidated_at", None)
            payload[str(path.relative_to(root))] = value
    assert len(payload) == 5
    return payload


def compare(session, count, threshold):
    source = session / "em2mem"
    items = load_document(source / "caption_root" / f"{session.name}_30sec.json")
    graphs = [
        json.loads(line)
        for p in sorted((source / "incremental/graph/deltas").glob("graph_delta_v*.jsonl"))
        for line in p.read_text().splitlines()
    ]
    by_doc = {r["source_doc_id"]: r for r in graphs}
    times = {"plain": [], "paged": []}
    captions = []
    with TemporaryDirectory(dir=session.parent) as tmp:
        roots = {tag: Path(tmp) / tag / "video" for tag in times}
        for root in roots.values():
            root.mkdir(parents=True)
        for i in range(1, count + 1):
            item = items[(i - 1) % len(items)]
            captions.append(
                dict(item, doc_id=f"doc_{i}", episode_id=f"ep_{i}", start=30 * (i - 1), end=30 * i)
            )
            results = {}
            for tag in list(times)[:: 1 if i % 2 else -1]:
                os.environ["EM2MEM_PAGE_THRESHOLD_BYTES"] = str(threshold if tag == "paged" else 0)
                target, metrics = publish(roots[tag], i, captions, by_doc[item["doc_id"]])
                times[tag].append(metrics)
                results[tag] = canonical(target)
            assert results["plain"] == results["paged"], i
        return {
            tag: dict(
                retained_bytes=retained_bytes(roots[tag]),
                total_written=sum(x["bytes"] for x in rows),
                last_four_ms=median(x["ms"] for x in rows[-4:]),
                rows=rows,
            )
            for tag, rows in times.items()
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--threshold", type=int, default=131072)
    args = parser.parse_args()
    print(json.dumps(compare(args.session, args.count, args.threshold)))
