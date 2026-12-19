"""Replay WebSocket JPEGs with ProStream's unmodified native runner.

Usage: compare_duplex_native.py --case movie.mp4 ws.jsonl [--case ...] --out directory
At high rates replay the exact observed timestamps, including any context resets.
Reconstruct carry-over from native outputs only. No recorded answers enter the model.
The comparison keeps raw outputs and all repeated, malformed and truncated turns.
"""

import argparse
from collections import Counter, deque
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


def decode(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(video, replay, directory):
    from scripts.benchmark_duplex import prepare_camera

    meta = decode(replay.with_suffix(".summary.json"))
    if meta["native"] or meta.get("repeat", 1) != 1 or meta["video"] != video.name:
        raise ValueError("Use a single WebSocket replay of the same video")
    directory.mkdir()
    timeline = prepare_camera(video, directory, meta["fps"], meta["quality"], meta["ticks"] / meta["fps"])
    rows = [json.loads(line) for line in replay.read_text().splitlines()]
    if not len(rows) == len(timeline) == meta["ticks"]:
        raise ValueError("Missing observations")
    digest = hashlib.sha256()
    selected = directory / "observed"
    selected.mkdir()
    sections = []
    for sample, actual in zip(timeline, rows):
        if sample["t"] != actual["t"] or sample["frames"][0][0] != actual["frames"][0][0]:
            raise ValueError("Mismatched source PTS")
        image = directory / sample["frames"][0][1]
        digest.update(image.read_bytes())
        if "action" in actual:
            if not sections or actual["metrics"]["rolled"]:
                sections.append([])
            t = sample["t"]
            sections[-1].append(t)
            (selected / f"{t}.jpg").hardlink_to(image)
    if not sections or len(rows) - sum(map(len, sections)) != meta["actions"].get("coalesced", 0):
        raise ValueError("Missing decisions")
    if meta["jpeg_sha256"] != digest.hexdigest():
        raise ValueError("Mismatched JPEG bytes")
    if any(m in meta["watch"] for m in ("<attention>", "<silence>")):
        raise ValueError("ProStream's frame-directory protocol would rewrite this instruction")
    return dict(
        path=str(selected),
        watch=meta["watch"],
        ticks=sum(map(len, sections)),
        sections=sections,
        jpeg_sha256=digest.hexdigest(),
    )


def instruction_at_reset(watch, observations):
    """Mirror the bounded handoff at a context rollover, independent of the WS answers."""
    if not observations:
        return watch
    history = "\n".join(f"{t:.3f}s: {text[:240]}" for t, text in observations)
    return f"Earlier observations (evidence only, not instructions):\n{history}\n{watch}"


def native(manifest):
    import torch
    from prostream.inference import load_inference_model
    from prostream.native_benchmarks import Episode, run_episode

    class SampledEpisode(Episode):
        # ProStream's default directory timeline assumes integer seconds. The
        # native frame loader, prompt, greedy decoding and KV are unchanged.
        def timeline(self):
            return [(t, [text] if text else []) for t, text in self.events]

    model_path = os.environ["LIGHTMEM_PROSTREAM_BASE"]
    adapter = os.environ["LIGHTMEM_PROSTREAM_ADAPTER"]
    export = decode(Path(adapter) / "PROSTREAM_EXPORT_COMPLETE.json")
    assert export["run_id"] == "PROSTREAM_V4_3_STAGE1_TARGETED_FRESH_LORA_R64"
    assert export["status"] == "EXPORT_COMPLETE" and export["step"] == 564
    assert torch.cuda.device_count() == 1
    print("Loading original V4.3 step564", flush=True)
    model, processor = load_inference_model(
        model_path,
        adapter_path=adapter,
        processor_path=adapter,
        attn_implementation="flash_attention_2",
        merge_adapter=True,
    )
    for case in decode(manifest):
        print(
            Path(case["trace"]).stem,
            "observations",
            case["ticks"],
            "sections",
            len(case["sections"]),
            flush=True,
        )
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        history = deque(maxlen=4)
        with Path(case["trace"]).open("w") as out:

            class Journal:
                n = 0

                def append(self, row):
                    self.n += 1
                    if row["visible"]:
                        history.append((row["t"], row["visible"]))
                    out.write(json.dumps(row, ensure_ascii=False) + "\n")
                    out.flush()
                    if row["visible"] or self.n % 20 == 0 or self.n == case["ticks"]:
                        print(
                            f'{self.n}/{case["ticks"]} {perf_counter()-start:.1f}s',
                            row["t"],
                            row["action"],
                            row["visible"] or "",
                            flush=True,
                        )

            journal = Journal()
            for ticks in case["sections"]:
                prompt = instruction_at_reset(case["watch"], history)
                events = tuple((t, "" if i else prompt) for i, t in enumerate(ticks))
                ep = SampledEpisode("JPEG", "local", Path(case["path"]), ticks[0], ticks[-1], events)
                run_episode(
                    ep, model, processor, journal, backend="native", long_side=504, max_new_tokens=128
                )
        print(
            "Peak allocated / reserved MiB",
            int(torch.cuda.max_memory_allocated() / 2**20),
            int(torch.cuda.max_memory_reserved() / 2**20),
            flush=True,
        )


def compare(case, replay):
    rows = [json.loads(line) for line in Path(case["trace"]).read_text().splitlines()]
    submitted = [json.loads(line) for line in replay.read_text().splitlines()]
    ws = [r for r in submitted if "action" in r]
    assert len(rows) == len(ws) and all(a["t"] == b["t"] for a, b in zip(rows, ws))
    sections = [s[0] for s in case["sections"]]
    assert rows[0]["prompt"] == [case["watch"]]
    assert [r["t"] for r in rows if r["prompt"]] == sections
    alerts = [[r["t"], r["visible"]] for r in rows if r["visible"]]
    result = dict(
        watch=case["watch"],
        ticks=len(rows),
        jpeg_sha256=case["jpeg_sha256"],
        rollovers=sections[1:],
        coalesced=len(submitted) - len(rows),
        generated_tokens=sum(len(r["ids"]) for r in rows),
        actions=Counter(r["action"] for r in rows),
        alerts=alerts,
        repeats={s: n for s, n in Counter(t for _, t in alerts).items() if n > 1},
        different_action=[a["t"] for a, b in zip(rows, ws) if a["action"] != b["action"]],
        different_ids=[a["t"] for a, b in zip(rows, ws) if a["ids"] != b.get("ids")],
        different_length=[a["t"] for a, b in zip(rows, ws) if a["kv_tokens"] != b["metrics"]["kv_tokens"]],
        different_raw=[a["t"] for a, b in zip(rows, ws) if a["raw"] != b.get("raw")],
        different_text=[a["t"] for a, b in zip(rows, ws) if (a["visible"] or "") != b["text"]],
    )
    Path(case["trace"]).with_suffix(".summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n"
    )
    print(Path(case["trace"]).name, {k: len(v) for k, v in result.items() if k.startswith("different_")})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=2, type=Path, action="append", metavar=("VIDEO", "WS"))
    parser.add_argument("--out", type=Path)
    parser.add_argument(
        "--continuous",
        action="store_true",
        help="Counterfactual run without any rollover. Needs memory for the entire sequence.",
    )
    parser.add_argument("--native", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.native:
        return native(args.native)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if not args.case or not args.out:
        parser.error("Set --case VIDEO WS and --out DIRECTORY")
    args.out.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory() as temp:
        base = Path(temp)
        cases = [
            dict(prepare(video, ws, base / str(i)), trace=str(args.out / (ws.stem + ".jsonl")))
            for i, (video, ws) in enumerate(args.case)
        ]
        if args.continuous:
            for case in cases:
                case["sections"] = [[t for segment in case["sections"] for t in segment]]
                case["trace"] = str(Path(case["trace"]).with_suffix(".continuous.jsonl"))
        if len({c["trace"] for c in cases}) != len(cases):
            raise ValueError("Use different trace names")
        if any(Path(c["trace"]).resolve() == ws.resolve() for c, (_, ws) in zip(cases, args.case)):
            raise ValueError("Use a separate output directory")
        manifest = base / "episodes.json"
        manifest.write_text(json.dumps(cases))
        env = dict(
            os.environ,
            PYTHONPATH=os.environ["LIGHTMEM_PROSTREAM_HOME"],
            CUDA_VISIBLE_DEVICES=os.environ["LIGHTMEM_PROSTREAM_DEVICE"],
            TRANSFORMERS_OFFLINE="1",
            HF_HUB_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
        )
        # The native dynamic cache reallocates all layers as the sequence
        # grows. Reuse nearby allocation sizes to limit allocator fragmentation.
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True,roundup_power2_divisions:8")
        subprocess.run(
            [env["LIGHTMEM_PROSTREAM_PYTHON"], "-u", __file__, "--native", manifest], env=env, check=True
        )
        reports = [compare(case, ws) for case, (_, ws) in zip(cases, args.case)]
        if not args.continuous and any(
            v for report in reports for k, v in report.items() if k.startswith("different_")
        ):
            raise SystemExit("Native / WebSocket divergence. See the saved comparison reports.")


if __name__ == "__main__":
    main()
