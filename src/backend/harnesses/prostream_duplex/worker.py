"""Token-granular scheduling of independent stream continuations on one GPU."""

import argparse
from collections import deque
import queue
import socket
import threading
import time
import traceback

from .protocol import pack, read_message


def receive(sock, commands):
    try:
        with sock.makefile("rb") as reader:
            while True:
                commands.put(read_message(reader))
    except (EOFError, OSError, ValueError):
        commands.put(None)


def serve(sock, model):
    commands = queue.Queue(maxsize=32)
    threading.Thread(target=receive, args=(sock, commands), daemon=True).start()
    jobs = deque()

    def send(turn, item):
        sock.sendall(pack(dict(item, id=turn)))

    def handle(command):
        if command is None:
            raise EOFError
        row, frames = command
        if row["op"] == "step":
            # A rapid replacement must retire any job touching this same KV slot.
            for old, generator in list(jobs):
                if old["sid"] == row["sid"] and old["lane"] == row["lane"]:
                    jobs.remove((old, generator))
                    generator.close()
                    send(old["id"], {"type": "done", "action": "cancelled"})
            job = (row, model.step(row, frames))
            if row["lane"] == "query":
                jobs.appendleft(job)
            else:
                jobs.append(job)
            return
        for job in list(jobs):
            old, generation = job
            if (row["op"] == "cancel" and row["id"] == old["id"]) or (
                row["op"] == "drop" and row["sid"] == old["sid"]
            ):
                jobs.remove(job)
                generation.close()
                send(old["id"], {"type": "done", "action": "cancelled"})
        if row["op"] == "drop":
            model.drop(row["sid"])

    try:
        while True:
            if not jobs:
                handle(commands.get())
            while not commands.empty():
                handle(commands.get_nowait())
            if not jobs:
                continue
            row, generation = jobs.popleft()
            try:
                event = next(generation)
            except Exception:
                traceback.print_exc()
                if row["lane"] == "watch":
                    model.sessions.pop(row["sid"], None)
                send(row["id"], {"type": "failed"})
                continue
            if event is not None:
                send(row["id"], event)
            if event and event["type"] == "done":
                generation.close()
            else:
                jobs.append((row, generation))
    except (EOFError, BrokenPipeError, ConnectionResetError):
        return
    finally:
        for _, generation in jobs:
            generation.close()


def main():
    args = argparse.ArgumentParser()
    args.add_argument("--fd", type=int, required=True)
    args.add_argument("--base", required=True)
    args.add_argument("--adapter", required=True)
    args.add_argument("--context", type=int, required=True)
    args.add_argument("--eager", action="store_true")
    args.add_argument("--no-visual-graph", action="store_true")
    opts = args.parse_args()
    started = time.perf_counter()
    import torch
    from .native import NativeModel

    with socket.socket(fileno=opts.fd) as sock:
        model = NativeModel(
            opts.base, opts.adapter, opts.context, graph=not opts.eager, visual_graph=not opts.no_visual_graph
        )
        with torch.inference_mode():
            model.warmup()
            metrics = dict(
                model_load_s=round(time.perf_counter() - started, 2),
                device=torch.cuda.get_device_name(),
                context=opts.context,
                graph=model.graph,
                visual_graph=model.visual_graph,
                attention=model.model.config.text_config._attn_implementation,
            )
            sock.sendall(pack(dict(type="ready", metrics=metrics)))
            serve(sock, model)


if __name__ == "__main__":
    main()
