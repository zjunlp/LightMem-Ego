"""Compare two checkouts against one archive of actual event frames.

The baseline must be trusted Python source. Without --model this is CPU only.
With --model, send the selected frames to the configured OpenAI-compatible API.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import runpy
from time import perf_counter

from harnesses.em2mem_online.memory.short_term import visual_delta, micro_event_refiner
from harnesses.em2mem_online.preprocess.image_transport import frame_blocks


def variants(baseline_backend):
    root = baseline_backend / "harnesses/em2mem_online"
    previous = runpy.run_path(str(root / "memory/short_term/visual_delta.py"))
    transport = runpy.run_path(str(root / "preprocess/image_transport.py"))
    return {
        "before": (previous["PROMPT"], transport["frame_blocks"]),
        "after": (visual_delta.PROMPT, frame_blocks),
    }


def observed(session):
    with (session / "short_term/archive/micro_events_all.jsonl").open() as stream:
        for row in map(json.loads, stream):
            frames = row["refine"].get("observed_frames")
            if frames:
                yield row["end_time"], frames


def measure(client, model, variant, end, frames, content):
    result = dict(version=variant, end=end, input_frames=len(frames))
    start = perf_counter()
    try:
        response = client.chat.completions.create(
            model=model,
            response_format={"type": "json_object"},
            messages=[
                {"role": "system", "content": micro_event_refiner.SYSTEM_PROMPT},
                {"role": "user", "content": content},
            ],
        )
        result.update(total_s=round(perf_counter() - start, 4))
        if response.usage:
            result.update(tokens=response.usage.completion_tokens, prompt_tokens=response.usage.prompt_tokens)
        data = micro_event_refiner._extract_json_object(response.choices[0].message.content)
        payload = visual_delta.expand(data, frames)
        result.update(caption=payload["refined_caption"], valid_unique=len(payload["visual_observations"]))
    except Exception as exc:
        result.update(error=type(exc).__name__, total_s=round(perf_counter() - start, 4))
    return result


def run(args):
    encoders = variants(args.baseline_backend)
    samples = dict(observed(args.session))
    if not samples or not set(args.ends).issubset(samples):
        raise ValueError("Expected event end times with observed captures")
    args.output.mkdir(parents=True, exist_ok=False)
    inputs = {}
    rows = []
    for end, frames in samples.items():
        for name, (prompt, encode) in encoders.items():
            content = [{"type": "text", "text": prompt}] + encode(args.session, frames, 8, numbered=True)
            if args.model and end in args.ends:
                inputs[end, name] = content
            rows.append(
                dict(
                    end=end,
                    variant=name,
                    frames=len(frames),
                    blocks=len(content) // 2,
                    bytes=len(json.dumps(content, separators=(",", ":")).encode()),
                )
            )
    (args.output / "transport.json").write_text(json.dumps(rows))
    if not args.model:
        return

    from openai import OpenAI

    def compare(index_end):
        i, end = index_end
        order = list(encoders)[:: 1 if i % 2 == 0 else -1]
        return [measure(client, args.model, name, end, samples[end], inputs[end, name]) for name in order]

    with OpenAI(timeout=45, max_retries=0) as client, ThreadPoolExecutor(args.workers) as pool, (
        args.output / "pairs.jsonl"
    ).open("x") as log:
        for pair in pool.map(compare, enumerate(args.ends)):
            for row in pair:
                print(json.dumps(row), file=log, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("baseline_backend", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--model")
    parser.add_argument("--ends", type=float, nargs="+", default=[])
    args = parser.parse_args()
    if args.model and not args.ends:
        parser.error("Choose event end times with --ends before calling the API")
    run(args)
