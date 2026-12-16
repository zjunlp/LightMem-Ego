"""Validate a matched streaming QA experiment against the actual source video."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean, median

from scripts.benchmark_video import sample_frames
from scripts.compare_video_runs import fingerprint, qa, rows, timings


def verify_frames(video, roots, fps):
    manifest = []
    for root in roots:
        events = (root / "sessions/video/stream/frame_events.jsonl").read_text().splitlines()
        manifest.append([r for line in events if (r := json.loads(line))["event_type"] == "frame_received"])
    count = retained = 0
    for sequence, seconds, jpeg in sample_frames(video, fps):
        saved = []
        for root, records in zip(roots, manifest):
            row = records[sequence]
            path = root / "sessions/video/stream/frames" / f"frame_{sequence:06d}.jpg"
            if (row["frame_index"] != sequence or abs(row["relative_ts_ms"] - seconds * 1000) > 1
                    or row["metadata"]["size_bytes"] != len(jpeg)):
                raise ValueError(f"Ingestion mismatch at frame {sequence}")
            saved.append(path.is_file())
            if saved[-1] and path.read_bytes() != jpeg:
                raise ValueError(f"Source mismatch at frame {sequence}")
        if any(saved) != all(saved):
            raise ValueError("Runs have different retained images")
        retained += all(saved)
        count += 1
    if not retained or any(len(records) != count for records in manifest):
        raise ValueError("Unexpected frame count")
    return dict(samples=count, retained_jpegs=retained)


def summarize(roots, questions):
    runs = []
    for root in roots:
        run = qa(root, questions)
        stats = run["summary"]
        stats["wall_including_barriers"] = stats.pop("wall")
        stats["active_qa_seconds"] = round(sum(a["seconds"] for a in run["answers"]), 4)
        run["preload_seconds"] = timings(root)["preload"]
        run["preload_http"] = [item for item in rows(root, "provider") if item["stage"] == "preload"]
        for answer in run["answers"]:
            if (not answer.get("ttft_ms") or answer.get("model_ttft_ms") is None
                    or not answer["latency"]["cache_hit"] or answer["generation_status"] != "multimodal_success"):
                raise ValueError("Expected a real streamed multimodal answer from a warm engine")
            answer["before_generation_ms"] = round(answer["ttft_ms"] - answer["model_ttft_ms"], 2)
        if sum(x["endpoint"] == "chat/completions" and x["status"] == 200 for x in run["http"]) != len(questions):
            raise ValueError("Expected one successful generation per question")
        runs.append(run)
    answers = [a for run in runs for a in run["answers"]]
    summary = {f"median_{k}": round(median(a[k] for a in answers), 2)
               for k in ("ttft_ms", "model_ttft_ms", "before_generation_ms", "seconds")}
    summary.update(mean_ttft_ms=round(mean(a["ttft_ms"] for a in answers), 2),
                   mean_qa_seconds=round(mean(sum(a["seconds"] for a in r["answers"]) for r in runs), 3),
                   mean_preload_seconds=round(mean(r["preload_seconds"] for r in runs), 3))
    return dict(summary=summary, runs=runs)


def compare(video, questions, before, after, fps):
    roots = before + after
    if len(before) != len(after) or len(set(root.resolve() for root in roots)) != len(roots):
        raise ValueError("Use equally many independent runs in each group")
    checksums = {fingerprint(root) for root in roots}
    if len(checksums) != 1:
        raise ValueError("Mismatched published snapshots")
    with video.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return dict(video=video.name, video_sha256=digest, snapshot_sha256=checksums.pop(),
                fps=fps, verified_frames=verify_frames(video, roots, fps),
                before=summarize(before, questions), after=summarize(after, questions))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("questions", type=Path)
    parser.add_argument("--before", type=Path, nargs="+", required=True)
    parser.add_argument("--after", type=Path, nargs="+", required=True)
    parser.add_argument("--fps", type=float, default=2)
    args = parser.parse_args()
    result = compare(args.video, json.loads(args.questions.read_text()), args.before, args.after, args.fps)
    print(json.dumps(result, indent=2, ensure_ascii=False))
