"""Measure causal V4.3 observer turns directly or through the real duplex WebSocket.

Native mode uses the same PTS sampler as ProStream. Socket mode sends one JPEG
per tick like a browser. No annotations, future frames or captions enter the model.
"""

import argparse
import asyncio
import hashlib
from collections import Counter
from contextlib import asynccontextmanager
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))


def prepare_native(video, directory, paths):
    # Runs in the separate ProStream Python env, CPU only.
    from PIL import Image
    from prostream.native_benchmarks import Episode, observations, stream
    from prostream.config import load_company_paths
    from prostream.media import configure_media_paths, resize_frame_long_side

    if paths:
        configure_media_paths(load_company_paths(paths))
    duration = float(
        subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=duration",
                "-of",
                "csv=p=0",
                video,
            ]
        )
    )
    episode = Episode("EGO", video.stem, video, 0, duration, ())
    rows = []
    for t, _, pts, frames, _ in stream(episode):
        batch = []
        for i, (stamp, pixels) in enumerate(observations(pts, frames)):
            if stamp > t:
                raise ValueError("Non-causal sample")
            name = f"frame{t}_{i}.png"
            Image.fromarray(resize_frame_long_side(pixels, 504)).save(directory / name, compress_level=1)
            batch.append((stamp, name))
        rows.append(dict(t=t, frames=batch))
    (directory / "timeline.json").write_text(json.dumps(rows))


def prepare_camera(video, directory, fps, quality, seconds):
    """Pre-encode outside the latency clock. Select the latest source PTS <= each tick."""
    import cv2

    cv2.setNumThreads(2)
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError("Cannot open video")
    rows, previous = [], None
    period = 1 / (cap.get(cv2.CAP_PROP_FPS) or 30)
    origin = None
    try:
        while True:
            ok, image = cap.read()
            if not ok and not previous:
                break
            pts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if origin is None:
                origin = pts
            t = pts - origin if ok else previous[0] + period
            if ok and previous and t < previous[0]:
                raise ValueError("Non-monotonic video PTS")
            while previous and t > len(rows) / fps + 1e-8:
                stamp, pixels = previous
                tick = len(rows) / fps
                if seconds and tick >= seconds:
                    return rows
                if not 0 <= stamp <= tick + 1e-8:
                    raise ValueError("No causal video frame at tick")
                h, w = pixels.shape[:2]
                scale = min(1, 504 / max(w, h))
                image_out = cv2.resize(
                    pixels, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
                )
                filename = f"{len(rows)}.jpg"
                if not cv2.imwrite(str(directory / filename), image_out, [cv2.IMWRITE_JPEG_QUALITY, quality]):
                    raise IOError("Cannot write frame")
                rows.append(dict(t=tick, frames=[(stamp, filename)]))
            if not ok:
                break
            previous = (t, image)
    finally:
        cap.release()
    if not rows:
        raise ValueError("No samples at the requested frame rate")
    return rows


def percentiles(values):
    import numpy as np

    if not values:
        return {}
    return dict(
        n=len(values),
        p50=round(float(np.median(values)), 2),
        p95=round(float(np.percentile(values, 95)), 2),
        maximum=round(max(values), 2),
    )


def summary(rows):
    answers = [row for row in rows if row.get("action") == "answer"]
    result = dict(
        actions=dict(Counter(r.get("action", "coalesced") for r in rows)),
        gpu_peak_mib=max((r.get("metrics", {}).get("gpu_peak_mib", 0) for r in rows), default=0),
        peak_kv_tokens=max((r.get("metrics", {}).get("kv_tokens", 0) for r in rows), default=0),
        visual_graph_ticks=sum(bool(r.get("metrics", {}).get("visual_graph")) for r in rows),
        rollovers=[r["t"] for r in rows if r.get("metrics", {}).get("rolled")],
        alerts=[[r["t"], r.get("text")] for r in answers],
    )
    counts = Counter(row.get("text") for row in answers)
    result["repeats"] = {text: n for text, n in counts.items() if n > 1}
    for name in (
        "control_ms",
        "first_content_ms",
        "worker_ms",
        "queue_ms",
        "send_late_ms",
        "client_first_ms",
        "client_done_ms",
        "client_audio_ms",
        "client_ack_ms",
    ):
        values = [r.get(name, r.get("metrics", {}).get(name)) for r in rows]
        result[name] = percentiles([v for v in values if v is not None])
    return result


def elapsed(start):
    return round(1000 * (perf_counter() - start), 2)


class Trace:
    def __init__(self, path, count):
        self.start = perf_counter()
        self.count = count
        self.file = path.open("w", encoding="utf-8")
        self.rows = []

    def append(self, row):
        self.rows.append(row)
        self.file.write(json.dumps(row, ensure_ascii=False) + "\n")
        self.file.flush()
        if "action" in row:
            self.progress(len(self.rows), row)

    def progress(self, n, row):
        if n % 20 == 0 or row.get("action") == "answer" or n == self.count:
            print(
                f"{n}/{self.count} · {perf_counter()-self.start:.1f}s · "
                f'{row["t"]:.2f}s {row["action"]} {row.get("text","")}',
                flush=True,
            )

    def finish(self):
        self.file.close()
        # Socket voice packets may arrive after a completed text turn.
        Path(self.file.name).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in self.rows))


async def native(args, timeline, directory, trace):
    from harnesses.prostream_duplex.engine import LocalEngine
    from harnesses.prostream_duplex.protocol import Capture

    engine = LocalEngine()
    sid = "duplex-benchmark"
    info = await engine.acquire(sid)
    try:
        trace.start = perf_counter()
        for sample in timeline:
            frames = [Capture(t, (directory / name).read_bytes()) for t, name in sample["frames"]]
            start = perf_counter()
            first = None
            async for event in engine.stream(
                sid,
                str(sample["t"]),
                images=frames,
                lane="watch",
                generation=0,
                t=sample["t"],
                text=args.watch,
            ):
                if event["type"] == "delta" and first is None:
                    first = elapsed(start)
                elif event["type"] == "done":
                    trace.append(
                        dict(**sample, **event, client_first_ms=first, client_done_ms=elapsed(start))
                    )
        return dict(wall_s=round(perf_counter() - trace.start, 3), **info["metrics"])
    finally:
        await engine.release(sid)


@asynccontextmanager
async def open_session(api, watch, voice):
    import httpx
    import websockets

    api = api.rstrip("/") + "/v2/sessions"
    async with httpx.AsyncClient(trust_env=False, timeout=200) as http:
        begin = perf_counter()
        response = await http.post(
            api,
            json=dict(
                harness_id="prostream_duplex",
                transport_id="duplex_ws",
                runtime={"watch": watch, "proactive": True},
            ),
        )
        response.raise_for_status()
        session = response.json()["session"]
        endpoint = api + "/" + session["session_id"]
        ws_url = "ws" + endpoint[4:] + "/duplex"
        try:
            async with websockets.connect(ws_url, proxy=None, compression=None, max_size=8 << 20) as ws:
                ready = json.loads(await ws.recv())
                if ready["type"] != "ready" or (voice and not ready["voice"]):
                    raise RuntimeError("Duplex or speech not enabled")
                if voice:
                    await ws.send(json.dumps({"type": "voice", "enabled": True}))
                yield ws, http, endpoint, elapsed(begin)
        finally:
            # Normal WS disconnect also stops the session. Cover failed handshakes.
            failed = sys.exc_info()[0] is not None
            try:
                for _ in range(60):
                    status = await http.get(endpoint, timeout=5)
                    if not status.raise_for_status().json()["session"]["active"]:
                        break
                    await asyncio.sleep(0.05)
                else:
                    (await http.post(endpoint + "/stop")).raise_for_status()
            except httpx.HTTPError:
                if not failed:
                    raise
                print("Server unavailable at cleanup. Preserving original replay error.", file=sys.stderr)


async def socket(args, timeline, directory, trace):
    async with open_session(args.api, args.watch, args.voice) as (ws, _, _, startup):
        return await replay(ws, args, timeline, directory, trace, startup)


async def replay(ws, args, timeline, directory, trace, startup):
    sent, audio_turns, pending = {}, {}, {}
    signal = asyncio.Event()
    all_acks = asyncio.Event()
    trace.start = perf_counter()

    async def receive():
        async for raw in ws:
            msg = json.loads(raw)
            op, data = msg.get("event_type", msg.get("type")), msg.get("payload", msg)
            if op in {"duplex.error", "control.error"}:
                raise RuntimeError(data.get("error", data.get("message")))
            if op == "duplex.audio" and data.get("first"):
                seq = audio_turns.get(data["turn"])
                if seq is not None:
                    trace.rows[seq].update(
                        client_audio_ms=elapsed(sent[seq]), audio_cached=data.get("cached", False)
                    )
                    signal.set()
            if op == "ingest.ack":
                if not data["accepted"]:
                    raise ValueError(data["reason"])
                seq = data["sequence_id"]
                trace.rows[seq].update(client_ack_ms=elapsed(sent[seq]), ack=data["status"])
                if seq == len(timeline) - 1:
                    if not all("ack" in r for r in trace.rows):
                        raise RuntimeError("Missing frame acknowledgements")
                    all_acks.set()
            if op not in {"agent.response.delta", "duplex.turn"}:
                continue
            seq = data["sequence"]
            if op == "agent.response.delta":
                audio_turns[data["turn"]] = seq
                trace.rows[seq].setdefault("client_first_ms", elapsed(sent[seq]))
            else:
                trace.rows[seq].update(data, client_done_ms=elapsed(sent[seq]))
                trace.progress(seq + 1, trace.rows[seq])
                if seq in pending:
                    pending.pop(seq).set()
                signal.set()
        raise RuntimeError("Connection closed during replay")

    async def send():
        for i, sample in enumerate(timeline):
            frame = (directory / sample["frames"][-1][1]).read_bytes()
            if args.speed:
                await asyncio.sleep(max(0, trace.start + sample["t"] / args.speed - perf_counter()))
            row = dict(sample, sequence=i)
            trace.append(row)
            if not args.speed:
                done = pending[i] = asyncio.Event()
            sent[i] = perf_counter()
            if args.speed:
                row["send_late_ms"] = round(1000 * (sent[i] - trace.start - sample["t"] / args.speed), 2)
            await ws.send(struct.pack("!BId", 1, i, sample["t"]) + frame)
            if not args.speed:
                await asyncio.wait_for(done.wait(), 30)
        while "action" not in trace.rows[-1]:
            signal.clear()
            await asyncio.wait_for(signal.wait(), 30)
        wall = round(perf_counter() - trace.start, 3)
        if args.voice:
            try:
                async with asyncio.timeout(5):
                    while any(r.get("action") == "answer" and "client_audio_ms" not in r for r in trace.rows):
                        signal.clear()
                        await signal.wait()
            except TimeoutError:
                print("Some answers did not yield audio", flush=True)
        # A coalescing ACK describes replacement of an older pending frame.
        # A missing WebSocket event must never be counted as a model decision.
        await asyncio.wait_for(all_acks.wait(), 5)
        omissions = sum("action" not in r for r in trace.rows)
        if omissions != sum(r.get("ack") == "coalesced" for r in trace.rows):
            raise RuntimeError("Missing decisions without corresponding coalescing acknowledgements")
        return dict(startup_ms=startup, wall_s=wall)

    tasks = [asyncio.create_task(receive()), asyncio.create_task(send())]
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for task in done:
            task.result()
        return tasks[1].result()
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--output", type=Path, default=Path("duplex.jsonl"))
    parser.add_argument("--native", action="store_true", help="Direct model worker, exact ProStream PTS")
    parser.add_argument("--prepare", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--paths", help="ProStream media config for native sampling")
    parser.add_argument("--api", default="http://127.0.0.1:17865/api")
    parser.add_argument("--watch", default="Report each new action in one short sentence.")
    parser.add_argument("--fps", type=float, default=1)
    parser.add_argument("--quality", type=int, default=82)
    parser.add_argument("--seconds", type=float)
    parser.add_argument("--speed", type=float, default=0, help="0 sequential, 1 realtime, >1 accelerated")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--voice", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        return prepare_native(args.video, args.prepare, args.paths)
    if (
        not 0 < args.fps <= 10
        or not 1 <= args.quality <= 100
        or not math.isfinite(args.speed)
        or args.speed < 0
        or args.repeat < 1
        or (args.seconds is not None and (not math.isfinite(args.seconds) or args.seconds <= 0))
    ):
        parser.error("Bad fps, quality, speed or repeat")
    if args.native and (args.voice or args.speed or args.fps != 1 or args.repeat != 1):
        parser.error("Native mode uses the original causal timeline, no voice or resampling")
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        if args.native:
            env = dict(os.environ, PYTHONPATH=os.environ["LIGHTMEM_PROSTREAM_HOME"], CUDA_VISIBLE_DEVICES="")
            cmd = [os.environ["LIGHTMEM_PROSTREAM_PYTHON"], __file__, str(args.video), "--prepare", tmp]
            if args.paths:
                cmd.extend(["--paths", args.paths])
            subprocess.run(cmd, check=True, env=env)
            rows = json.loads((directory / "timeline.json").read_text())
            if args.seconds:
                rows = [x for x in rows if x["t"] < args.seconds]
        else:
            frames = prepare_camera(args.video, directory, args.fps, args.quality, args.seconds)
            digest = hashlib.sha256()
            for sample in frames:
                digest.update((directory / sample["frames"][0][1]).read_bytes())
            rows = [
                dict(item, t=(i * len(frames) + j) / args.fps)
                for i in range(args.repeat)
                for j, item in enumerate(frames)
            ]
        if not rows:
            parser.error("No frames on this timeline")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        trace = Trace(args.output, len(rows))
        try:
            stats = asyncio.run((native if args.native else socket)(args, rows, directory, trace))
        finally:
            trace.finish()
        result = dict(
            video=args.video.name,
            native=args.native,
            watch=args.watch,
            fps=args.fps,
            jpeg_sha256=None if args.native else digest.hexdigest(),
            quality=None if args.native else args.quality,
            voice=args.voice,
            repeat=args.repeat,
            ticks=len(rows),
            speed=args.speed,
            **stats,
            **summary(trace.rows),
        )
        args.output.with_suffix(".summary.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
        print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
