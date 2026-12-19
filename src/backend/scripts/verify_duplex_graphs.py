"""Check every logit and K/V layer against ProStream's original HF implementation.

Opt-in. Run this script with LIGHTMEM_PROSTREAM_PYTHON and explicitly select one GPU.
"""

import json
import os
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def verify():
    os.environ["CUDA_VISIBLE_DEVICES"] = os.environ["LIGHTMEM_PROSTREAM_DEVICE"]
    os.environ["HF_HUB_OFFLINE"] = "1"
    sys.path.insert(0, os.environ["LIGHTMEM_PROSTREAM_HOME"])
    import torch
    from prostream.dataset import SYSTEM_PROMPT
    from prostream.streamingbench_eval import _Qwen3VLIncrementalKVSession
    from harnesses.prostream_duplex.native import NativeModel

    runner = NativeModel(
        os.environ["LIGHTMEM_PROSTREAM_BASE"], os.environ["LIGHTMEM_PROSTREAM_ADAPTER"], 8192
    )
    rng = np.random.default_rng(23)
    cases = []
    checks = 0

    def reference():
        return _Qwen3VLIncrementalKVSession(runner.model, runner.processor, SYSTEM_PROMPT)

    def compare(label, operation, fast, ref):
        nonlocal checks
        expected = operation(ref)
        actual = operation(fast)
        if fast.snapshot() != ref.snapshot():
            raise AssertionError(f"{label}: KV length or M-RoPE drift")
        torch.testing.assert_close(actual.float(), expected.float(), atol=0, rtol=0, msg=label)
        fast.decoder.commit(fast.cur_len)
        assert len(fast.pkv.layers) == len(ref.pkv.layers)
        equal = []
        for layer, other in zip(fast.pkv.layers, ref.pkv.layers):
            for a, b in ((layer.keys, other.keys), (layer.values, other.values)):
                assert a.shape == b.shape
                equal.append(torch.eq(a, b).all())
        bad = torch.nonzero(~torch.stack(equal)).flatten().tolist()
        if bad:
            raise AssertionError(f"{label}: K/V mismatch in layers {sorted(set(i // 2 for i in bad))}")
        checks += 1
        return actual.clone()

    with torch.inference_mode():
        runner.warmup()
        streams = {lane: (runner._kv("one", lane), reference()) for lane in ("watch", "query")}
        tail = torch.tensor(
            [
                [
                    runner.tok.convert_tokens_to_ids("<|im_end|>"),
                    *runner.tok.encode("\n", add_special_tokens=False),
                ]
            ]
        )
        shapes = [
            (288, 504),
            (504, 288),
            (368, 368),
            (288, 504),
            (288, 504),
            (504, 288),
            (368, 368),
            (504, 288),
            (288, 504),
        ]
        covered = set()
        for i, (stamp, shape) in enumerate(zip((0, 1, 8, 10, 11, 12, 13, 100, 101), shapes)):
            for lane, (fast, ref) in streams.items():
                pixels = rng.integers(0, 256, (*shape, 3), dtype=np.uint8)
                images = [(stamp, "CURRENT", pixels)]
                if 4 <= i < 7:
                    earlier = rng.integers(0, 256, (288, 504, 3), dtype=np.uint8)
                    images.insert(0, (stamp - 1, "HISTORY" if lane == "query" else "CURRENT", earlier))
                args = runner._encode(
                    fast, stamp, images, "What is visible?" if not i else "", watch=lane == "watch"
                )
                fast.graphed = False
                before = fast.snapshot()
                prefill = compare("prefill", lambda kv: kv._forward_chunk(*args), fast, ref)
                expected_graph = shape != (368, 368) and (len(images) == 1 or lane == "query")
                assert fast.graphed == expected_graph
                width = args[0].shape[1]
                if expected_graph and lane == "watch" and i > 0:
                    assert runner.plans[width].vision is runner.vision
                    covered.add(width)
                # Cancel after writing a generated token. No stale prefix may
                # affect the next forward or the other lane sharing graph buffers.
                fast.step_token(runner.response)
                fast.restore(before)
                ref.restore(before)
                replay = compare("rollback replay", lambda kv: kv._forward_chunk(*args), fast, ref)
                torch.testing.assert_close(prefill, replay, atol=0, rtol=0)
                for token in (runner.silence if i % 2 else runner.response, 1000 + i):
                    compare("decode", lambda kv: kv.step_token(token), fast, ref)
                compare("tail", lambda kv: kv._forward_chunk(tail, None, None), fast, ref)
                cases.append(
                    dict(lane=lane, shape=shape, images=len(images), graph=fast.graphed, tokens=fast.cur_len)
                )
        assert covered == {width for width, plan in runner.plans.items() if plan.vision is not None}
        fast, ref = streams["watch"]
        # Text-only prefills with a matching width must not use a vision graph.
        text_only = torch.full((1, min(covered)), 2500)
        compare("same-width text", lambda kv: kv._forward_chunk(text_only, None, None), fast, ref)
        # Cross a capacity boundary on the generated token itself, then roll
        # back in the expanded storage and write a different token instead.
        padding = torch.arange(4096 - fast.cur_len, dtype=torch.long).view(1, -1) + 2500
        compare("fill prefix", lambda kv: kv._forward_chunk(padding, None, None), fast, ref)
        assert all(layer.k.size(1) == 4096 for layer in fast.pkv.layers)
        before = fast.snapshot()
        compare("grow", lambda kv: kv.step_token(runner.response), fast, ref)
        assert all(layer.k.size(1) == 8192 for layer in fast.pkv.layers)
        fast.restore(before)
        ref.restore(before)
        compare("overwrite after growth", lambda kv: kv.step_token(runner.silence), fast, ref)
        runner.drop("one")
        assert not runner.slots
        other = runner._kv("other", "query")
        args = runner._encode(other, 0, [], "Are there any images?", watch=False)
        compare("reuse", lambda kv: kv._forward_chunk(*args), other, reference())
        print(
            json.dumps(
                dict(
                    exact_logits=True,
                    exact_kv=True,
                    rollback=True,
                    graph_reuse=True,
                    growth=True,
                    checks=checks,
                    layers=len(other.pkv.layers),
                    prefill_widths=sorted(covered),
                    cases=cases,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    verify()
