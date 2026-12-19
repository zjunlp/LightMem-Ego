"""Measure local JPEG input costs. Optional --models and --event-model send IPI captures to the configured provider."""
import argparse
import base64
import json
from io import BytesIO
from pathlib import Path
from statistics import median
from time import perf_counter

from PIL import Image

from harnesses.em2mem_online.preprocess import image_transport as transport


def legacy_qa(path):
    with Image.open(path) as image:
        image.thumbnail((512, 512), Image.Resampling.LANCZOS)
        buf = BytesIO()
        image.save(buf, "JPEG", quality=85, optimize=True)
        return base64.b64encode(buf.getbuffer()).decode("ascii")


def new_qa(path):
    return transport.encode_image(path, (512, 512), 85)


def image_block(encoded):
    return {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + encoded}}


def measure(fn, repeats):
    timings = []
    for _ in range(repeats):
        transport.CACHE.clear()
        start = perf_counter()
        blocks = fn()
        cold = perf_counter()
        again = fn()
        end = perf_counter()
        assert blocks == again
        timings.append(((cold - start) * 1000, (end - cold) * 1000))
    return dict(blocks=sum(b["type"] == "image_url" for b in blocks),
                payload_bytes=len(json.dumps(blocks, separators=(",", ":")).encode()),
                cold_ms=round(median(t[0] for t in timings), 3),
                repeat_ms=round(median(t[1] for t in timings), 3))


def local(root, repeats):
    paths = sorted(root.glob("frame_*.jpg"))
    if len(paths) < 16:
        raise ValueError("Expected at least 16 frame_*.jpg files")
    paths = [paths[round(i * (len(paths) - 1) / 15)] for i in range(16)]
    frames = [dict(path=p.name, timestamp=int(p.stem.split("_")[-1]) / 2) for p in paths]
    eight = paths[::2]
    # Same shared workers on both QA paths to isolate resizing and encoding.
    def qa(encoder):
        return [image_block(s) for s in transport.ordered_map(encoder, eight)]

    return dict(files=[p.name for p in paths], repeats=repeats,
                qa_old_8=measure(lambda: qa(legacy_qa), repeats),
                qa_new_8=measure(lambda: qa(new_qa), repeats),
                event_old_8=measure(lambda: [image_block(base64.b64encode(p.read_bytes()).decode("ascii"))
                                             for p in eight], repeats),
                event_new_8=measure(lambda: transport.frame_blocks(root, frames[::2], 8), repeats),
                event_new_16=measure(lambda: transport.frame_blocks(root, frames, 8), repeats))


def stream(client, model, content):
    text = []
    first = None
    start = perf_counter()
    with client.chat.completions.create(model=model, stream=True, temperature=0, max_tokens=150,
                                        messages=[{"role": "user", "content": content}]) as chunks:
        for chunk in chunks:
            part = chunk.choices[0].delta.content if chunk.choices else None
            if part:
                text.append(part)
                if first is None and part.strip():
                    first = round(perf_counter() - start, 3)
    return dict(ttft_s=first, total_s=round(perf_counter() - start, 3), answer="".join(text))


def replay(root, models, source):
    from openai import OpenAI

    answers = json.loads(source.read_text())["after"]["runs"][0]["answers"]
    variants = [(models[0], legacy_qa), *((model, new_qa) for model in models)]
    with OpenAI(timeout=40, max_retries=0) as client:
        for i, entry in enumerate(answers):
            offset = i % len(variants)
            for model, encoder in variants[offset:] + variants[:offset]:
                content = [{"type": "text", "text": "仅凭所给视频截图，用一句中文回答。没有对应证据时明确说缺失。"
                            + entry["question"]}]
                for t in entry["frames"]:
                    content.append({"type": "text", "text": f"{t}s"})
                    content.append(image_block(encoder(root / f"frame_{round(t * 2):06d}.jpg")))
                try:
                    result = stream(client, model, content)
                except Exception as exc:
                    result = {"error": type(exc).__name__}
                yield dict(id=i + 1, model=model, codec=encoder.__name__, frames=entry["frames"], **result)


# Recreate the previous compact prompt only for controlled comparisons.
_LEGACY_SUFFIX = (
    "\nBe concise. Give one short caption retaining legible names and key actions. "
    "Use short phrases per observed frame. Omit repeated attributes, use empty lists for "
    "absent changes and preserve visible transitions, timestamps and exact paths."
)


def _measure_event(client, model, root, event, legacy):
    from types import SimpleNamespace
    from harnesses.em2mem_online.memory.short_term.micro_event_refiner import MicroEventRefiner

    metrics = {}

    def create(**kwargs):
        if legacy:
            kwargs["messages"][-1]["content"][0]["text"] += _LEGACY_SUFFIX
        response = client.chat.completions.create(**kwargs)
        if response.usage:
            metrics.update(tokens=response.usage.completion_tokens, prompt_tokens=response.usage.prompt_tokens)
        return response

    refiner = MicroEventRefiner(backend="openai", model=model, max_images=8, compact=not legacy)
    refiner._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    begin = perf_counter()
    try:
        payload = refiner._refine_openai(event, root)
        result = refiner._apply_payload(event, payload)
        valid = result["visual_observations"]
        metrics.update(caption=result["event_caption_refined"], input_frames=len(result["refine"]["observed_frames"]),
                       returned=len(payload.get("visual_observations", [])),
                       valid_unique=len({r["path"] for r in valid}), accepted=valid)
    except Exception as exc:
        metrics["error"] = type(exc).__name__
    return dict(total_s=round(perf_counter() - begin, 3), **metrics)


def replay_events(root, model, paired=False):
    """Fixed consecutive 16-capture samples in the IPI demo, without transcripts."""
    from openai import OpenAI

    captures = sorted(root.glob("frame_*.jpg"))
    with OpenAI(timeout=45, max_retries=0) as client:
        for i, start in enumerate((49.5, 90, 129) * (2 if paired else 1)):
            frames = [dict(path=p.name, timestamp=int(p.stem.split("_")[-1]) / 2)
                      for p in captures if int(p.stem.split("_")[-1]) >= start * 2][:16]
            if len(frames) != 16:
                raise ValueError(f"Expected 16 frames at {start}s")
            event = dict(event_id=f"sample_{start}", start_time=start,
                         end_time=frames[-1]["timestamp"], keyframes=frames)
            order = (True, False) if i % 2 == 0 else (False, True)
            for legacy in order if paired else (False,):
                result = _measure_event(client, model, root, event, legacy)
                yield dict(start=start, model=model, trial=i // 3 + 1,
                           version="before" if legacy else "after", **result)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("frame_dir", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--repeats", type=int, default=15)
    p.add_argument("--models", nargs="+")
    p.add_argument("--event-model")
    p.add_argument("--paired-events", action="store_true", help="Compare old/new event prompts twice (12 calls)")
    p.add_argument("--source", type=Path, default=Path("docs/benchmarks/streaming_answers_20261217.json"))
    args = p.parse_args()
    if args.paired_events and not args.event_model:
        p.error("--paired-events requires --event-model")
    data = {"cpu": local(args.frame_dir, args.repeats), "replay": []}
    args.output.write_text(json.dumps(data, indent=2))
    if args.models:
        for row in replay(args.frame_dir, args.models, args.source):
            data["replay"].append(row)
            print(row["id"], row["model"], row.get("ttft_s", row.get("error")), flush=True)
            args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    if args.event_model:
        data["events"] = []
        for row in replay_events(args.frame_dir, args.event_model, args.paired_events):
            data["events"].append(row)
            args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2))
