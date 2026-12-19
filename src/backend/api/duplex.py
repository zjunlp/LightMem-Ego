"""Low-latency duplex transport for explicitly enabled, private deployments."""

import asyncio
import json
import math
import struct
from urllib.parse import urlsplit

from anyio import CancelScope
from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from contracts.errors import HarnessError
from ingress import normalize_observation_payload

# Kind, unsigned sequence number and source time in seconds, network byte order.
HEADER = struct.Struct("!BId")
MEDIA = {1: ("image", "jpeg"), 2: ("audio", "pcm"), 3: ("image", "png"), 4: ("image", "jpeg")}


def unpack_media(sid, packet):
    if len(packet) <= HEADER.size:
        raise ValueError("Missing media")
    kind, seq, t = HEADER.unpack_from(packet)
    if kind not in MEDIA or not math.isfinite(t) or not 0 <= t <= 10**7:
        raise ValueError("Invalid media header")
    modality, encoding = MEDIA[kind]
    return normalize_observation_payload(
        session_id=sid,
        source_id="duplex",
        modality=modality,
        encoding=encoding,
        sequence_id=seq,
        source_timestamp_ns=round(t * 1e9),
        payload_bytes=packet[HEADER.size :],
        metadata={"sample_rate": 16000, "channels": 1} if kind == 2 else {"snapshot": kind == 4},
    )


async def control(harness, cmd):
    if not isinstance(cmd, dict):
        raise ValueError("Expected a command")
    op = cmd.get("type")
    if op == "watch":
        if not isinstance(cmd.get("text"), str) or type(cmd.get("reset", False)) is not bool:
            raise ValueError("Invalid watch")
        await harness.watch(cmd["text"], reset=cmd.get("reset", False))
    elif op == "query":
        seq = cmd.get("sequence", 0)
        if type(seq) is not int or not 0 <= seq <= 0xFFFFFFFF:
            raise ValueError("Invalid sequence")
        # ask() schedules the reply. Never await the generation in the receiver.
        await harness.ask(cmd.get("text"), seq)
    elif op == "interrupt":
        await harness.interrupt()
    elif op == "voice" and harness.voice and type(cmd.get("enabled")) is bool:
        harness.voice.enable(cmd["enabled"])
    elif op == "mic.stop" and harness.voice:
        await harness.voice.flush()
    elif op == "ping":
        return {"type": "pong"}
    else:
        raise HarnessError("Unsupported duplex command.", 422)
    return {"type": "control.ack", "action": op}


def build_duplex_router():
    router = APIRouter(prefix="/v2/sessions/{session_id}", tags=["duplex"])

    @router.websocket("/duplex")
    async def socket(ws: WebSocket, session_id: str):
        container = ws.app.state.platform
        harness = container.harness_service.get(session_id)
        session = container.session_store.get(session_id)
        origin = ws.headers.get("origin")
        if (
            container.settings.playground.enabled
            or not harness
            or not session
            or session["transport_id"] != "duplex_ws"
            or not harness.capabilities().metadata.get("full_duplex")
            or (origin and urlsplit(origin).netloc != ws.headers.get("host"))
        ):
            await ws.close(code=1008)
            return
        if harness.socket_active:
            await ws.close(code=1008)
            return
        harness.socket_active = True
        lock = asyncio.Lock()

        async def send(item):
            async with lock:
                await asyncio.wait_for(ws.send_json(item), 5)

        async def events():
            async for event in container.event_service.subscribe(session_id, replay_limit=0):
                await send(event)

        async def receive():
            await send(
                dict(
                    type="ready",
                    session_id=session_id,
                    voice=bool(harness.voice),
                    status=harness.runtime_snapshot(),
                )
            )
            while True:
                message = await asyncio.wait_for(ws.receive(), 300)
                if message["type"] == "websocket.disconnect":
                    break
                try:
                    data = message.get("bytes")
                    if data is not None:
                        obs = unpack_media(session_id, data)
                        ack = await container.ingress_gateway.ingest(obs, persist_media=False)
                        if obs.modality != "audio" or not ack.accepted:
                            await send(dict(type="ingest.ack", **ack.to_dict()))
                    else:
                        raw = message.get("text") or ""
                        if len(raw) > 8192:
                            raise ValueError("Command too long")
                        await send(await control(harness, json.loads(raw)))
                except (ValueError, RecursionError, HarnessError) as exc:
                    error = str(exc) if isinstance(exc, HarnessError) else "Invalid duplex message."
                    await send({"type": "control.error", "error": error})

        tasks = []
        try:
            await ws.accept()
            tasks = [asyncio.create_task(events()), asyncio.create_task(receive())]
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
            for task in done:
                task.result()
        except (WebSocketDisconnect, asyncio.TimeoutError, OSError):
            pass
        finally:
            # ASGI servers may cancel the endpoint as soon as its peer disconnects.
            with CancelScope(shield=True):
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                try:
                    await ws.close()
                except (RuntimeError, WebSocketDisconnect, OSError):
                    pass
                if container.harness_service.get(session_id) is harness:
                    await container.session_service.stop_session(session_id)

    return router
