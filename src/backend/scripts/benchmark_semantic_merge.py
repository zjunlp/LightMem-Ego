"""Replay existing graph deltas without a provider. Use a fresh temp session per run."""
import argparse
import json
import shutil
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter

from harnesses.em2mem_online.memory.incremental.semantic_delta import generate_semantic_delta
from em2mem.documents import load_document, PARTS


def replay(source, model, generate=generate_semantic_delta):
    graph = source / "em2mem/incremental/graph/deltas"
    deltas = sorted(graph.glob("graph_delta_v*.jsonl"))
    if not deltas:
        raise ValueError("No graph deltas")
    with TemporaryDirectory(dir=source.parent) as tmp:
        session = Path(tmp) / source.name
        for name in ("caption_root", "sidecar_root"):
            shutil.copytree(source / "em2mem" / name, session / "em2mem" / name)
        output = session / "em2mem/semantic_root" / f"semantic_memory_{model}.json"
        elapsed = 0.
        sizes = []
        memories = []
        for path in deltas:
            version = int(path.stem.rsplit("_v", 1)[1])
            start = perf_counter()
            generate(session_dir=session, version=version, graph_delta_path=path, model_name=model)
            elapsed += perf_counter() - start
            sizes.append(output.stat().st_size)
            memory = load_document(output)
            memory.pop("updated_at", None)
            for fact in memory["facts"]:
                fact.pop("created_at", None)
                fact.pop("consolidated_at", None)
            memories.append(memory)
        return dict(ms=round(elapsed * 1000, 3), written_bytes=sum(sizes) + sum(p.stat().st_size for p in (output.parent / PARTS).glob("*")), versions=len(deltas),
                    facts=len(memories[-1]["facts"])), memories


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--runs", type=int, default=5)
    args = parser.parse_args()
    times = []
    if args.runs < 1:
        parser.error("--runs must be positive")
    for _ in range(args.runs):
        result, _ = replay(args.session, args.model)
        times.append(result.pop("ms"))
    print(json.dumps(dict(result, median_ms=median(times), runs_ms=times)))
