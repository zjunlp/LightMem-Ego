"""Real WS probe: receive images during decoding, interrupt by command and simulated microphone.

Supply a video and short, clean spoken questions (16 kHz mono PCM16 WAV). Timing
is based on waveform samples, not on when the audio file finishes uploading.
"""

import argparse
import asyncio
from contextlib import suppress
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
from time import perf_counter as now
import wave

import numpy as np

from benchmark_duplex import open_session, percentiles, prepare_camera

WATCH = "每当画面中开始一个新动作时，用一句中文告诉我正在做什么。"
DESCRIBE = "请按顺序详细描述当前场景、每个人的动作、所有可见物品的形状、颜色、位置，至少写八十个字。"


def ms(start, end):
    return round(1000 * (end - start), 2)


def question_audio(path):
    with wave.open(str(path), "rb") as f:
        if f.getparams()[:3] != (1, 2, 16000):
            raise ValueError("Use uncompressed 16-kHz mono S16LE")
        samples = np.frombuffer(f.readframes(f.getnframes()), dtype="<i2")
    voiced = np.flatnonzero(np.abs(samples.astype(np.float32)) > 327.68)
    if not len(voiced) or len(samples) > 16000 * 15:
        raise ValueError("Expected a short, audible question")
    # Include 64 ms pre-roll and one second of silence to exercise normal VAD.
    start = max(0, voiced[0] - 1024)
    end = voiced[-1] + 1
    data = samples[start : end + 512].tobytes() + bytes(32000)
    return data, float(voiced[0] - start) / 16000, float(end - start) / 16000


class Probe:
    def __init__(self, ws, images):
        self.ws, self.images = ws, images
        self.cancelled = set()
        self.log = []
        self.seq = 0

    async def send(self, cmd, **args):
        self.seq += 1
        await self.ws.send(json.dumps(dict(type=cmd, sequence=self.seq, **args), ensure_ascii=False))

    async def frame(self, index):
        self.seq += 1
        await self.ws.send(struct.pack("!BId", 1, self.seq, index) + self.images[index])
        return self.seq

    async def speak(self, pcm, start):
        # Each packet becomes available after capturing its 512 samples.
        for k in range(0, len(pcm), 1024):
            packet = pcm[k : k + 1024]
            await asyncio.sleep(max(0, start + (k + len(packet)) / 32000 - now()))
            self.seq += 1
            await self.ws.send(struct.pack("!BId", 2, self.seq, k / 32000) + packet)

    async def get(self):
        row = json.loads(await asyncio.wait_for(self.ws.recv(), 20))
        name, p = row.get("event_type", row.get("type")), row.get("payload", row)
        when = now()
        if name in {"control.error", "duplex.error"} or (name == "ingest.ack" and not p["accepted"]):
            raise RuntimeError(str(p)[:300])
        if name == "duplex.interrupt":
            self.cancelled.update(p["turns"])
        if name in {"agent.response.delta", "duplex.audio", "duplex.turn"} and p["turn"] in self.cancelled:
            raise AssertionError("Stale output after interrupt")
        p.pop("pcm", None)
        self.log.append((name, p, when))
        return name, p, when

    async def take(self, kind, **match):
        while True:
            name, p, when = await self.get()
            if name == kind and all(p.get(k) == v for k, v in match.items()):
                return p, when

    async def complete(self, turn, start):
        text = audio = answer = None
        cached = False
        while answer is None or audio is None:
            name, p, when = await self.get()
            if p.get("turn") != turn:
                continue
            if name == "agent.response.delta" and text is None:
                text = when
            elif name == "duplex.audio" and audio is None:
                audio = when
                cached = p["cached"]
            elif name == "duplex.turn":
                if p["action"] != "answer" or not p.get("text") or text is None:
                    raise AssertionError(f"Unexpected terminal event {p}")
                answer = dict(
                    text=p["text"],
                    done_ms=ms(start, when),
                    prepared_ms=p["metrics"].get("prepared_ms"),
                    graph=p["metrics"]["visual_graph"],
                    evidence=p["evidence"],
                    first_ms=ms(start, text),
                )
        return dict(answer, audio_ms=ms(start, audio), audio_cached=cached)

    async def begin(self, question):
        start = now()
        await self.send("query", text=question)
        turn, _ = await self.take("duplex.question", text=question)
        return turn["turn"], start

    async def voice_interrupt(self, path, index):
        pcm, onset, offset = question_audio(path)
        turn, _ = await self.begin(DESCRIBE)
        await self.take("agent.response.delta", turn=turn)
        admitted = now()
        seq = await self.frame(index)
        _, ack = await self.take("ingest.ack", sequence_id=seq)
        # Let the current reply reach the speaker before the next question.
        if not any(n == "duplex.audio" and p["turn"] == turn for n, p, _ in self.log):
            await self.take("duplex.audio", turn=turn)
        start = now()
        sender = asyncio.create_task(self.speak(pcm, start))
        try:
            interrupt, stopped = await self.take("duplex.interrupt", reason="speech")
            if turn not in interrupt["turns"]:
                raise AssertionError("No in-flight reply at speech onset")
            transcript, heard = await self.take("duplex.transcript", final=True)
            if not transcript["text"]:
                raise AssertionError("Empty transcript")
            user, _ = await self.take("duplex.question", text=transcript["text"])
            answer = await self.complete(user["turn"], start + offset)
            await sender
        finally:
            sender.cancel()
            with suppress(asyncio.CancelledError):
                await sender
        muted = any(
            n == "duplex.turn" and p.get("lane") == "watch" and p.get("sequence") == seq and p.get("muted")
            for n, p, _ in self.log
        )
        if not muted:
            raise AssertionError("Video observation did not finish in the background")
        return dict(
            file=path.name,
            transcript=transcript["text"],
            image_ack_ms=ms(admitted, ack),
            muted_observation=muted,
            onset_interrupt_ms=ms(start + onset, stopped),
            endpoint_ms=ms(start + offset, heard),
            **answer,
        )


async def run(args, images):
    async with open_session(args.api, WATCH, True) as (ws, http, endpoint, startup):
        probe = Probe(ws, images)
        for i in range(args.start - 2, args.start + 1):
            await probe.take("duplex.turn", lane="watch", sequence=await probe.frame(i))
        manual = []
        for _ in range(3):
            turn, _ = await probe.begin(DESCRIBE)
            await probe.take("agent.response.delta", turn=turn)
            started = now()
            await probe.send("interrupt")
            info, stopped = await probe.take("duplex.interrupt", reason="user")
            assert turn in info["turns"]
            manual.append(ms(started, stopped))
        speech = []
        for i, path in enumerate(args.wav):
            row = await probe.voice_interrupt(path, args.start + i + 1)
            speech.append(row)
            print("speech", row, flush=True)
        prompts = [
            "现在画面中有什么？",
            "主要物品是什么颜色？",
            "What is happening now?",
            "此刻能看到什么动作？",
            f"第 {args.start - 2} 秒时发生了什么？",
            f"第 {args.start} 秒和第 {args.start + len(speech)} 秒时分别在做什么？",
        ]
        turns = []
        for question in prompts:
            answer = await probe.complete(*await probe.begin(question))
            turns.append(dict(question=question, **answer))
            print("query", turns[-1], flush=True)
        memories = (await http.get(endpoint + "/memories")).json()["memories"]
        if any(r["metadata"].get("question") == DESCRIBE for r in memories):
            raise AssertionError("An interrupted answer entered memory")
        await probe.send("watch", text=WATCH, reset=True)
        await probe.take("duplex.watch")
        if (await http.get(endpoint + "/memories")).json()["count"]:
            raise AssertionError("Reset did not clear memory")
        return dict(
            startup_ms=startup,
            manual_interrupt_ms=manual,
            speech=speech,
            typed=turns,
            speech_interrupt_ms=percentiles([t["onset_interrupt_ms"] for t in speech]),
            speech_first_ms=percentiles([t["first_ms"] for t in speech]),
            speech_audio_ms=percentiles([t["audio_ms"] for t in speech]),
            first_text_ms=percentiles([t["first_ms"] for t in turns]),
            audio_ms=percentiles([t["audio_ms"] for t in turns]),
            memories_before_reset=len(memories),
            interrupted=len(probe.cancelled),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("wav", type=Path, nargs="+")
    parser.add_argument("--api", default="http://127.0.0.1:17865/api")
    parser.add_argument("--start", type=int, default=67)
    parser.add_argument("--output", type=Path, default=Path("interaction.json"))
    args = parser.parse_args()
    with TemporaryDirectory() as tmp:
        directory = Path(tmp)
        rows = prepare_camera(args.video, directory, 1, 82, args.start + len(args.wav) + 1)
        if args.start < 2 or len(rows) <= args.start + len(args.wav):
            parser.error("Select a start inside the video, with room for all test questions.")
        images = {
            i: (directory / rows[i]["frames"][0][1]).read_bytes() for i in range(args.start - 2, len(rows))
        }
    result = asyncio.run(run(args, images))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print("manual", result["manual_interrupt_ms"], "typed", result["first_text_ms"])


if __name__ == "__main__":
    main()
