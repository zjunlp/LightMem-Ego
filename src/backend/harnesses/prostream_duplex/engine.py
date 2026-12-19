"""One isolated native model process per platform. Sessions never share a KV."""

import asyncio
import json
import os
from pathlib import Path
import socket

from contracts.errors import HarnessError
from .protocol import LENGTH, MAX_HEADER, pack


class LocalEngine:
    """Multiplex token streams without blocking the ingress event loop."""

    def __init__(self, max_sessions=2):
        self.limit = max_sessions
        self.sessions = set()
        self.pending = {}
        self.lock = asyncio.Lock()
        self.process = self.writer = self.pump = None
        self.info = {}

    async def _read(self, reader):
        (size,) = LENGTH.unpack(await reader.readexactly(LENGTH.size))
        if size > MAX_HEADER:
            raise ValueError("Bad worker message")
        return json.loads(await reader.readexactly(size))

    async def _receive(self, reader):
        try:
            while True:
                event = await self._read(reader)
                q = self.pending.get(event.pop("id"))
                if q is not None:
                    q.put_nowait(event)
        except (OSError, ValueError, asyncio.IncompleteReadError, asyncio.QueueFull):
            pass
        finally:
            for q in self.pending.values():
                if q.full():
                    q.get_nowait()
                q.put_nowait({"type": "failed"})

    async def _launch(self):
        root = Path(__file__).resolve().parents[2]
        python = os.environ["LIGHTMEM_PROSTREAM_PYTHON"]
        home = os.environ["LIGHTMEM_PROSTREAM_HOME"]
        # Never let a session choose the subprocess, GPU, checkpoint or environment.
        env = {k: os.environ[k] for k in ("HOME", "PATH", "LD_LIBRARY_PATH", "TMPDIR") if k in os.environ}
        env.update(
            PYTHONPATH=os.pathsep.join((str(root), home)),
            CUDA_VISIBLE_DEVICES=os.environ.get("LIGHTMEM_PROSTREAM_DEVICE", "0"),
            PYTORCH_CUDA_ALLOC_CONF=os.getenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            OPENBLAS_NUM_THREADS="1",
            OMP_NUM_THREADS="2",
        )
        parent, child = socket.socketpair()
        try:
            self.process = await asyncio.create_subprocess_exec(
                python,
                "-u",
                "-m",
                "harnesses.prostream_duplex.worker",
                "--fd",
                str(child.fileno()),
                "--base",
                os.environ["LIGHTMEM_PROSTREAM_BASE"],
                "--adapter",
                os.environ["LIGHTMEM_PROSTREAM_ADAPTER"],
                "--context",
                os.getenv("LIGHTMEM_PROSTREAM_CONTEXT", "98304"),
                *([] if os.getenv("LIGHTMEM_PROSTREAM_GRAPH", "1") != "0" else ["--eager"]),
                *([] if os.getenv("LIGHTMEM_PROSTREAM_VISUAL_GRAPH", "1") != "0" else ["--no-visual-graph"]),
                cwd=root,
                env=env,
                pass_fds=(child.fileno(),),
            )
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        reader, self.writer = await asyncio.open_connection(sock=parent)
        self.info = await asyncio.wait_for(self._read(reader), 180)
        if self.info.get("type") != "ready":
            raise RuntimeError("Worker startup failed")
        self.pump = asyncio.create_task(self._receive(reader))

    async def acquire(self, sid):
        async with self.lock:
            if sid in self.sessions or len(self.sessions) >= self.limit:
                raise HarnessError("Duplex model is busy. Stop another session first.", 429)
            if not self.sessions:
                try:
                    await self._launch()
                except BaseException as exc:
                    await self._shutdown()
                    if isinstance(exc, asyncio.CancelledError):
                        raise
                    raise HarnessError("ProStream did not load. Check the local worker log.", 503) from exc
            if self.pump.done():
                raise HarnessError("ProStream worker disconnected. Close existing sessions.", 503)
            self.sessions.add(sid)
            return self.info

    async def stream(self, sid, turn, *, images, **request):
        if sid not in self.sessions or self.pump.done():
            raise HarnessError("ProStream worker is unavailable.", 503)
        # One control event, bounded model output, then a terminal message.
        queue = self.pending[turn] = asyncio.Queue(maxsize=136)
        done = False
        try:
            self.writer.write(pack(dict(request, op="step", sid=sid, id=turn), images))
            await self.writer.drain()
            while True:
                row = await asyncio.wait_for(queue.get(), timeout=30)
                done = row["type"] in {"done", "failed"}
                if row["type"] == "failed":
                    raise HarnessError("ProStream inference failed. Check the local worker log.", 503)
                yield row
                if done:
                    return
        finally:
            if not done:
                self.cancel(turn)
            self.pending.pop(turn, None)

    def cancel(self, turn):
        if turn in self.pending and self.writer is not None and not self.writer.is_closing():
            self.writer.write(pack({"op": "cancel", "id": turn}))

    async def release(self, sid):
        async with self.lock:
            if sid not in self.sessions:
                return
            self.sessions.remove(sid)
            if not self.sessions:
                await self._shutdown()
            elif not self.pump.done():
                self.writer.write(pack({"op": "drop", "sid": sid}))

    async def _shutdown(self):
        if self.writer:
            self.writer.close()
            self.writer = None
        if self.pump:
            self.pump.cancel()
            await asyncio.gather(self.pump, return_exceptions=True)
            self.pump = None
        if self.process:
            try:
                await asyncio.wait_for(self.process.wait(), 5)
            except asyncio.TimeoutError:
                self.process.kill()
                await self.process.wait()
            self.process = None
        self.info = {}
