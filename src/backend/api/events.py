from __future__ import annotations

import asyncio
import json

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import StreamingResponse


def build_events_router() -> APIRouter:
    router = APIRouter(prefix="/v2/sessions/{session_id}", tags=["events"])

    @router.get("/events")
    async def list_events(session_id: str, request: Request, limit: int = 100):
        container = request.app.state.platform
        events = container.event_service.list_events(session_id, limit=limit)
        return {"status": "ok", "session_id": session_id, "events": events}

    @router.get("/events/stream")
    async def stream_events_sse(session_id: str, request: Request, replay_limit: int = 20):
        container = request.app.state.platform

        async def event_generator():
            async for evt in container.event_service.subscribe(session_id, replay_limit=replay_limit):
                if await request.is_disconnected():
                    break
                yield f"id: {evt['event_id']}\nevent: {evt['event_type']}\ndata: {json.dumps(evt, ensure_ascii=False)}\n\n"

        return StreamingResponse(
            event_generator(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @router.websocket("/ws")
    async def session_websocket(websocket: WebSocket, session_id: str):
        await websocket.accept()
        container = websocket.app.state.platform

        async def sender():
            async for evt in container.event_service.subscribe(session_id, replay_limit=20):
                await websocket.send_json(evt)

        send_task = asyncio.create_task(sender())
        try:
            while True:
                msg = await websocket.receive_json()
                cmd = str(msg.get("type") or "")
                if cmd == "ping":
                    await websocket.send_json({"type": "pong", "session_id": session_id})
                elif cmd == "task.cancel" and msg.get("task_id"):
                    try:
                        task = await container.task_service.cancel_task(session_id, str(msg["task_id"]))
                        await websocket.send_json({"type": "control.ack", "action": "task.cancel", "task": task})
                    except Exception as exc:
                        await websocket.send_json({"type": "control.error", "error": str(exc)})
                elif cmd == "query" and msg.get("question"):
                    try:
                        resp = await container.interaction_service.query(session_id, question=str(msg["question"]))
                        await websocket.send_json({"type": "query.result", "result": resp.to_dict()})
                    except Exception as exc:
                        await websocket.send_json({"type": "control.error", "error": str(exc)})
        except WebSocketDisconnect:
            pass
        finally:
            send_task.cancel()
            try:
                await send_task
            except (asyncio.CancelledError, Exception):
                pass

    return router
