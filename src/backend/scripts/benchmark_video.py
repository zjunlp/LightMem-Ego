"""Replay a local video into an isolated EM²Mem session with real provider calls."""
import argparse
import asyncio
import json
import os
import subprocess
import time
from threading import Lock
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from urllib.parse import urlsplit
from pathlib import Path


@contextmanager
def provider_timing(root, stage):
    """Record synchronous exchanges (through headers for SSE) without request data."""
    import httpx
    from unittest.mock import patch

    counts = Counter()
    lock = Lock()
    send = httpx.Client.send
    with (root / "provider.jsonl").open("a") as log:
        def timed(client, request, **kwargs):
            path = urlsplit(str(request.url)).path
            endpoint = next((name for name in ("audio/transcriptions", "chat/completions", "embeddings")
                             if path.endswith("/" + name)), None)
            if not endpoint:
                return send(client, request, **kwargs)
            start = time.perf_counter()
            status = "transport_error"
            try:
                response = send(client, request, **kwargs)
                status = response.status_code
                return response
            finally:
                row = dict(stage=stage, endpoint=endpoint, status=status,
                           seconds=round(time.perf_counter() - start, 4))
                if endpoint == "chat/completions" and status == 200 and not kwargs.get("stream"):
                    # Only inspect buffered, completed responses. Never consume SSE.
                    try:
                        usage = response.json().get("usage") or {}
                        for key in ("prompt_tokens", "completion_tokens"):
                            if type(usage.get(key)) is int:
                                row[key] = usage[key]
                    except (ValueError, AttributeError, httpx.ResponseNotRead):
                        pass
                if endpoint == "embeddings":
                    try:
                        inputs = json.loads(request.content).get("input")
                        row["vectors"] = len(inputs) if isinstance(inputs, list) else 1
                    except (ValueError, AttributeError, httpx.RequestNotRead):
                        pass
                with lock:
                    counts[f"{endpoint} {status}"] += 1
                    log.write(json.dumps(row) + "\n")
                    log.flush()

        with patch.object(httpx.Client, "send", timed):
            yield counts


@contextmanager
def measure(root, stage):
    started = time.perf_counter()
    yield
    seconds = round(time.perf_counter() - started, 4)
    print(stage, seconds, flush=True)
    with (root / "timings.jsonl").open("a") as log:
        print(json.dumps(dict(stage=stage, seconds=seconds)), file=log)


def sample_frames(video, fps):
    """Identical CPU decoding and sampling for ingestion and replay verification."""
    import cv2
    cv2.setNumThreads(1)
    capture = cv2.VideoCapture(str(video))
    rate = capture.get(cv2.CAP_PROP_FPS)
    count = 0
    try:
        if not capture.isOpened() or rate <= 0 or not 0 < fps <= rate:
            raise ValueError("Check video and sampling rate")
        index = 0
        while capture.grab():
            if index >= round(count * rate / fps):
                ok, frame = capture.retrieve()
                if not ok:
                    raise ValueError("Video decoding failed")
                h, w = frame.shape[:2]
                if w > 1280:
                    frame = cv2.resize(frame, (1280, round(h * 1280 / w)), interpolation=cv2.INTER_AREA)
                ok, data = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
                if not ok:
                    raise ValueError("Frame encoding failed")
                yield count, index / rate, data.tobytes()
                count += 1
            index += 1
    finally:
        capture.release()


def replay(root, video, model, fps, *, consumer=None, speed=0):
    from contracts.source import Observation
    from harnesses.em2mem_online.pipeline import OnlinePipeline

    pipeline = OnlinePipeline(dict(session_id="video", sessions_root=root / "sessions", model_id=model), on_events=consumer)
    pipeline.start()
    pipeline.origins["replay", "device_monotonic"] = 0
    started = time.perf_counter()
    count = 0
    try:
        for sequence, seconds, jpeg in sample_frames(video, fps):
            obs = Observation("video", "replay", "camera", "image", sequence, round(seconds * 1e9),
                              encoding="jpeg", payload_bytes=jpeg)
            if speed:
                time.sleep(max(0, started + seconds / speed - time.perf_counter()))
            status = pipeline.ingest(obs)
            if status != "accepted":
                raise RuntimeError(f"Frame {sequence} rejected: {status}")
            count += 1
    finally:
        pipeline.stop()
    print("frames", count, flush=True)


def _asr_client():
    from openai import OpenAI
    return OpenAI(timeout=float(os.getenv("EM2MEM_BENCH_ASR_TIMEOUT", "15")), max_retries=1)


def transcribe(event, video, asr, *, client=None):
    start, end = event["start_time"], event["end_time"]
    if end <= start:
        return []
    audio = subprocess.check_output([
        "ffmpeg", "-loglevel", "error", "-ss", str(start), "-i", str(video), "-t", str(end-start),
        "-vn", "-ar", "16000", "-ac", "1", "-f", "wav", "pipe:1",
    ])
    with (nullcontext(client) if client is not None else _asr_client()) as client:
        text = client.audio.transcriptions.create(file=("clip.wav", audio, "audio/wav"), model=asr).text.strip()
    return [dict(start=start, end=end, text=text)] if text else []

def refine(root, video, model, asr, workers):
    from harnesses.em2mem_online.memory.short_term import MSTStore
    from harnesses.em2mem_online.memory.short_term.micro_event_refiner import MicroEventRefiner

    folder = root / "sessions/video"
    store = MSTStore(folder)
    events = store.load_archive_events()
    if not events:
        raise RuntimeError("No video events")
    print("events", [(e["start_time"], e["end_time"], len(e["keyframes"])) for e in events], flush=True)

    def describe(event):
        if event.get("status") == "refined":
            return
        event = dict(event)
        if asr:
            with measure(root, "transcribe"):
                event["transcript_segments"] = transcribe(event, video, asr)
                event["transcript"] = " ".join(x["text"] for x in event["transcript_segments"])
        with measure(root, "caption"):
            result = MicroEventRefiner(backend="openai", model=model).refine_event(event, folder)
            if result["status"] != "refined":
                raise RuntimeError("Captioning failed: " + result["refine"]["last_refine_error"].split(":")[0])
            store.update_events([result])

    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(describe, events))


DEMO_QUESTIONS = [
    "视频开头展示的项目叫什么名字？",
    "第一个演示中，用户想找到什么物品？",
    "视频里的U盘放在了什么东西里面？",
    "用户找回物品后，演示切换到了什么场所？",
    "实验后半段提到了哪两种颜色，顺序如何？",
]


@contextmanager
def query_profile():
    from harnesses.em2mem_online.model_context import QueryModel, query_model

    profile = QueryModel(os.environ["OPENAI_MODEL"], os.environ["OPENAI_API_KEY"], os.environ["OPENAI_BASE_URL"])
    token = query_model.set(profile)
    try:
        yield profile
    finally:
        query_model.reset(token)
        asyncio.run(profile.close())


def questions(root, prompts, profile=None, *, stream_answers=False):
    from harnesses.em2mem_online.query import query_session

    if profile is None:
        with query_profile() as profile:
            return questions(root, prompts, profile, stream_answers=stream_answers)
    failures = []
    with (root / "answers.jsonl").open("w") as log:
        for i, question in enumerate(prompts):
            first = {}

            def receive(event):
                if (not first and event.get("type") == "delta" and event.get("stage") == "answer"
                        and str(event.get("delta") or "").strip()):
                    first["ttft_ms"] = round((time.perf_counter() - start) * 1000, 2)
                    first["model_ttft_ms"] = event.get("server_generation_elapsed_ms")

            start = time.perf_counter()
            result = query_session(
                "video", question, sessions_root=root / "sessions", cache=profile.engine_cache,
                stream_handler=receive if stream_answers else None,
                use_current=False, use_short_term=False, use_long_term=True,
                use_interaction_cache=False, cache_mode="off", retrieval_mode="text_only",
            )
            elapsed = round(time.perf_counter() - start, 4)
            raw = result.get("raw") or {}
            evidence = raw.get("selected_evidence") or result.get("retrieved_memories") or []
            debug = raw.get("llm_debug") or {}
            pack = raw.get("evidence_pack_summary") or {}
            row = dict(**first, budget=pack.get("budget"), query_type=result.get("query_type"),
                       tokens=(debug.get("evidence_text_budget") or {}).get("estimated_tokens"),
                       frames=[label.get("capture_time_seconds") for label in debug.get("image_labels", [])],
                       generation_status=debug.get("generation_status"), fallback=raw.get("fallback_used"),
                       question=question, seconds=elapsed, status=result.get("status"), answer=result.get("answer"),
                       latency=result.get("latency"), route=result.get("memory_route"),
                       sources=result.get("used_memory_sources"), ids=[e.get("evidence_id") or e.get("doc_id") for e in evidence])
            print(json.dumps(row, ensure_ascii=False), file=log, flush=True)
            print(i, elapsed, row["status"], row["ids"], flush=True)
            if ((stream_answers and not first) or row["status"] != "ok" or not row["answer"] or not evidence
                    or row["sources"] != ["M_lt"] or debug.get("local_fallback_used")):
                failures.append(i)
    if failures:
        raise RuntimeError(f"Missing grounded answer at zero-based question indices {failures}")


def evaluate(root, model, stage, prompts, *, stream_answers=False):
    sessions = root / "sessions"
    if stage == "episodes":
        from harnesses.em2mem_online.memory.short_term.mst_to_episodic import build_episodic_from_mst

        report = build_episodic_from_mst(session_id="video", sessions_root=sessions, backend="openai")
        print("episodes", report["generated_episode_count"], report["skipped_windows"], flush=True)
        if not report["generated_episode_count"]:
            raise RuntimeError("No closed 30-second episode. Check duration and refinement.")
    elif stage == "long":
        from harnesses.em2mem_online.memory.incremental import IncrementalMemoryAppender

        report = IncrementalMemoryAppender(session_id="video", sessions_root=sessions, project_root=root,
                                            model_name=model).append_ready_episodes()
        print("long", report.to_dict(), flush=True)
        if report.graph_lagging or report.semantic_lagging or not report.fast_memory_version:
            raise RuntimeError("Long-term components are not ready")
    else:
        questions(root, prompts, stream_answers=stream_answers)


def stream(root, args, model):
    from functools import partial
    from harnesses.em2mem_online.memory.stream_builder import StreamingMemoryBuilder

    started = time.perf_counter()

    def report(stage, end, elapsed):
        now = time.perf_counter() - started
        row = dict(stage=stage, video_end=end, wall=round(now, 4), seconds=round(elapsed, 4))
        with (root / "stream.jsonl").open("a") as log:
            print(json.dumps(row), file=log)
        print(row, flush=True)

    with (_asr_client() if args.asr else nullcontext()) as client:
        audio = partial(transcribe, video=args.video, asr=args.asr, client=client) if args.asr else None
        with StreamingMemoryBuilder(root / "sessions/video", model, workers=args.workers,
                                    transcribe=audio, report=report, realtime=args.realtime,
                                    excluded_intervals=args.exclude_visual) as builder:
            replay(root, args.video, model, args.fps, consumer=builder.submit, speed=args.speed)
            report("eof", builder.last, time.perf_counter() - started)


@contextmanager
def recorded_stage(root, stage):
    with provider_timing(root, stage) as counts, measure(root, stage):
        yield
    with (root / "requests.jsonl").open("a") as log:
        print(json.dumps(dict(stage=stage, responses=counts)), file=log)


def warm_replay(root, args, model):
    from harnesses.em2mem_online.query.snapshot_preload import SnapshotPreloader

    start = time.perf_counter()

    def report(status, version, seconds):
        with (root / "preload.jsonl").open("a") as log:
            print(json.dumps(dict(status=status, version=version, seconds=round(seconds, 4),
                                  cumulative_vector_hits=reader.vectors.hits,
                                  wall=round(time.perf_counter() - start, 4))), file=log)

    with query_profile() as profile:
        with recorded_stage(root, "stream"):
            reader = SnapshotPreloader(root / "sessions/video", profile, report=report).start()
            complete = False
            try:
                with measure(root, "build"):
                    stream(root, args, model)
                complete = True
            finally:
                with measure(root, "preload_drain"):
                    reader.close(drain=complete)
        if args.question:
            with recorded_stage(root, "qa"):
                questions(root, args.question, profile, stream_answers=args.stream_answers)


def paired_prompts(prompts, directory, side):
    """Wait outside the timed region for the other process to reach each turn."""
    other = "after" if side == "before" else "before"
    for index, prompt in enumerate(prompts):
        (directory / f"{side}{index}").touch(exist_ok=False)
        deadline = time.monotonic() + 125
        while not (directory / f"{other}{index}").exists():
            if time.monotonic() > deadline:
                raise TimeoutError("Other QA process did not reach the same turn")
            time.sleep(.015)
        yield prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--fps", type=float, default=2)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--asr", default="gpt-4o-transcribe")
    parser.add_argument("--exclude-visual", nargs=2, type=float, action="append", default=[], metavar=("START", "END"))
    parser.add_argument("--realtime", action="store_true", help="Derive summaries and triples from structured VLM observations")
    parser.add_argument("--prewarm", action="store_true",
                        help="Preload published snapshots and run supplied questions in the same process")
    parser.add_argument("--speed", type=float, default=1, help="Stream replay speed, 0 for unpaced")
    parser.add_argument("--stage", choices=["all", "stream", "replay", "refine", "episodes", "long", "qa"], default="all")
    parser.add_argument("--stream-answers", action="store_true", help="Measure time to the first visible answer delta")
    parser.add_argument("--warm-index", action="store_true", help="Load the published snapshot before QA timing")
    parser.add_argument("--pair-dir", type=Path, help="Fresh shared directory for simultaneous warm QA turns")
    parser.add_argument("--side", choices=["before", "after"])
    parser.add_argument("--questions-json", type=Path, help="List of [question, reference window starts, expected facts]")
    parser.add_argument("--question", action="append", help="Repeat to replace the demo questions")
    args = parser.parse_args()
    if args.questions_json:
        if args.question:
            parser.error("Choose --question or --questions-json")
        args.question = [row[0] for row in json.loads(args.questions_json.read_text())]
    if args.pair_dir or args.side:
        if not (args.side and args.pair_dir and args.warm_index and args.stage == "qa" and args.question):
            parser.error("Pairing requires --pair-dir, --side, --warm-index, --stage qa and explicit questions")
        args.pair_dir.mkdir(parents=True, exist_ok=True)
        args.question = paired_prompts(args.question, args.pair_dir.resolve(), args.side)
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    args.video = args.video.resolve()
    if args.prewarm and args.stage != "stream":
        parser.error("--prewarm requires --stage stream")
    if args.speed < 0:
        parser.error("--speed cannot be negative")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.stage in {"all", "replay", "stream"} and (root / "sessions/video").exists():
        parser.error("Use a fresh output folder for a new video")
    os.chdir(root)
    model = os.environ["OPENAI_MODEL"]
    os.environ.setdefault("EM2MEM_INCREMENTAL_REFRESH_HIPPORAG_CACHE", "0")
    os.environ.setdefault("EM2MEM_LOCAL_LLM_ENABLED", "0")
    os.environ.setdefault("EM2MEM_MEMORY_GENERATION_BACKEND", "llm")
    os.environ.setdefault("EM2MEM_MST_EPISODIC_MODEL", model)
    os.environ.setdefault("EM2MEM_MEMORY_MODEL", model)
    os.environ.setdefault("EM2MEM_SEMANTIC_EMBED_CACHE_DIR", str(root / ".cache/semantic"))
    os.environ.setdefault("EM2MEM_QUERY_ANSWER_RETRIES", "1")
    os.environ.setdefault("EM2MEM_CHAT_COMPLETIONS_FALLBACK_ATTEMPTS", "1")
    os.environ.setdefault("EM2MEM_OPENAI_TIMEOUT_SECONDS", "45")
    os.environ.setdefault("EM2MEM_TEXT_EMBED_BACKEND", "openai")
    os.environ.setdefault("EM2MEM_MEMORY_PROVIDER", "openai")
    os.environ.setdefault("EM2MEM_MULTISCALE_WORKERS", str(args.workers))
    os.environ.setdefault("EM2MEM_FRAME_STREAM_MAX_EVENT_SECONDS", "6")
    os.environ.update(LIGHTMEM_MEDIA_ROOT=str(root / "sessions"), EM2MEM_FRAME_STREAM_ENQUEUE_REFINE="0",
                      EM2MEM_FRAME_STREAM_ENABLE_MST="1", EM2MEM_AUTO_VISUAL_EMBEDDING="0",
                      EM2MEM_MST_SEMANTIC_ENABLED="0", EM2MEM_INCREMENTAL_HIPPORAG_REFRESH_SUBPROCESS="0")
    stages = ["replay", "refine", "episodes", "long", "qa"]
    if args.stage == "stream":
        stages = ["stream"]
        os.environ.update(EM2MEM_ALIGN_EPISODE_WINDOWS="1", EM2MEM_PARALLEL_EPISODE="1",
                          EM2MEM_DEFER_OPEN_SCALE_REWRITE="1")
    if args.prewarm:
        return warm_replay(root, args, model)
    for stage in stages:
        if args.stage in {"all", stage}:
            if stage == "qa" and args.warm_index:
                with query_profile() as profile:
                    from harnesses.em2mem_online.query.snapshot_preload import SnapshotPreloader
                    with recorded_stage(root, "preload"):
                        SnapshotPreloader(root / "sessions/video", profile).refresh()
                    with recorded_stage(root, "qa"):
                        questions(root, args.question or DEMO_QUESTIONS, profile, stream_answers=args.stream_answers)
                continue
            with recorded_stage(root, stage):
                if stage == "stream":
                    stream(root, args, model)
                elif stage == "replay":
                    replay(root, args.video, model, args.fps)
                elif stage == "refine":
                    refine(root, args.video, model, args.asr, args.workers)
                else:
                    evaluate(root, model, stage, args.question or DEMO_QUESTIONS,
                             stream_answers=args.stream_answers)


if __name__ == "__main__":
    main()
