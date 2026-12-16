"""Compare a prewarmed stream with a cold QA run over a copy of its published memory."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median


def rows(root, name):
    return [json.loads(line) for line in (root / f"{name}.jsonl").read_text().splitlines()]


def fields(row, names):
    return {key: row[key] for key in names.split() if key in row}


def timings(root):
    return {row["stage"]: row["seconds"] for row in rows(root, "timings")}


def fingerprint(root):
    directory = root / "sessions/video/em2mem"
    config = json.loads((directory / "memory_config.json").read_text())
    snapshot = (directory.parent / config["latest_snapshot_path"]).resolve()
    if not snapshot.is_relative_to(directory.resolve()) or not snapshot.is_dir():
        raise ValueError("Expected a published snapshot inside the benchmark session")
    digest = hashlib.sha256()
    for file in sorted(snapshot.rglob("*.json")):
        digest.update(str(file.relative_to(snapshot)).encode())
        digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def qa(root, questions):
    answers = []
    for reference, raw in zip(questions, rows(root, "answers"), strict=True):
        question, starts, _ = reference
        if (raw["question"] != question or raw["status"] != "ok"
                or raw["sources"] != ["M_lt"] or raw["fallback"]):
            raise ValueError("Inconsistent question or missing long-term answer")
        item = fields(raw, "question seconds tokens frames answer ids generation_status sources fallback ttft_ms model_ttft_ms")
        item["latency"] = fields(raw["latency"], "engine_load_ms cache_hit long_term_retrieval_ms "
                                "evidence_pack_ms generation_ms comparison_embedding_ms candidate_count retained_count time_lookup frame_lookup")
        if starts:
            retrieved = [int(doc.split("_")[2]) for doc in item["ids"]]
            item["covered"] = set(starts).issubset(retrieved)
            item["covered_first_two"] = set(starts).issubset(retrieved[:2])
        answers.append(item)
    stats = dict(wall=timings(root)["qa"], first=answers[0]["seconds"],
                 median=round(median(x["seconds"] for x in answers), 4),
                 images=sum(len(x["frames"]) for x in answers),
                 evidence_tokens=sum(x["tokens"] for x in answers))
    if len(answers) > 1:
        stats["warm_median"] = median(x["seconds"] for x in answers[1:])
    for name in ("long_term_retrieval_ms", "evidence_pack_ms", "generation_ms"):
        stats[name] = median(a["latency"][name] for a in answers)
    http = [row for row in rows(root, "provider") if row["stage"] == "qa"]
    return dict(summary=stats, answers=answers, http=http)


def compare(live, cold, questions):
    checksum = fingerprint(live)
    if fingerprint(cold) != checksum:
        raise ValueError("Runs used different snapshots")
    events = rows(live, "stream")
    preloads = rows(live, "preload")
    stream = dict(timings=timings(live), preload=preloads, events=events,
                  http=[r for r in rows(live, "provider") if r["stage"] == "stream"])
    return dict(snapshot_sha256=checksum, stream=stream, cold=qa(cold, questions), warm=qa(live, questions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("live", type=Path)
    parser.add_argument("cold", type=Path)
    parser.add_argument("questions", type=Path)
    args = parser.parse_args()
    result = compare(args.live, args.cold, json.loads(args.questions.read_text()))
    print(json.dumps(result, ensure_ascii=False, indent=2))
