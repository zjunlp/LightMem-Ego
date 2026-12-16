import os
from fastapi.responses import JSONResponse
from harnesses.em2mem_online.preprocess.io_utils import read_json
from harnesses.em2mem_online.preprocess.io_utils import write_json_atomic
from services.em2mem import common
from api.em2mem import controls
from services.em2mem import schemas
from services.em2mem import streaming
from fastapi import APIRouter


router = APIRouter()


@router.get("/stream/active")
async def stream_active() -> JSONResponse:
    if not common._env_bool("EM2MEM_SINGLE_ACTIVE_SESSION", False):
        return JSONResponse(
            status_code=200,
            content={
                "status": "multi_session_mode",
                "active": False,
                "session_id": None,
                "message": "single active session is disabled; clients must keep and use their own session_id",
            },
        )
    try:
        from harnesses.em2mem_online.streaming.pipeline.active_session import read_active_session_id
        from harnesses.em2mem_online.streaming.pipeline.stream_status import build_stream_status

        session_id = read_active_session_id(common.PROJECT_ROOT)
        if not session_id:
            return JSONResponse(status_code=200, content={"status": "not_found", "active": False, "session_id": None})
        if not common._valid_session_id(session_id):
            return JSONResponse(status_code=200, content={"status": "invalid_active_session", "active": False, "session_id": session_id})
        session_dir = common.ONLINE_SESSIONS_DIR / session_id
        if not session_dir.exists():
            return JSONResponse(status_code=200, content={"status": "missing_session", "active": False, "session_id": session_id})
        stream_state = read_json(session_dir / "stream" / "stream_state.json", default={})
        if not isinstance(stream_state, dict):
            stream_state = {}
        stream_status = str(stream_state.get("stream_status") or stream_state.get("status") or "").strip().lower()
        if controls.stream_status in {"ended", "stopped", "aborted", "cancelled", "canceled"}:
            return JSONResponse(
                status_code=200,
                content={
                    "status": controls.stream_status,
                    "active": False,
                    "session_id": session_id,
                    "stream_status": controls.stream_status,
                },
            )
        status = build_stream_status(common.PROJECT_ROOT, session_dir)
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "active": True,
                "session_id": session_id,
                "input_mode": stream_state.get("input_mode"),
                "stream_status": status.get("stream_status"),
                "can_ask": bool(status.get("can_ask")),
                "rokid": status.get("rokid"),
                "live": status.get("live"),
                "webrtc": status.get("webrtc"),
                "live_ingest": status.get("live_ingest"),
                "memory": status.get("memory"),
                "stream": status,
            },
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "active": False, "message": str(exc)})


@router.get("/session/{session_id}/query_warmup")
async def query_warmup_status(session_id: str) -> JSONResponse:
    if not common._valid_session_id(session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    payload = read_json(session_dir / "em2mem" / "query_warmup_state.json", default={})
    if not isinstance(payload, dict) or not payload:
        return JSONResponse(status_code=200, content={"status": "not_started", "session_id": session_id})
    return JSONResponse(status_code=200, content=payload)


@router.get("/rokid/stream/active")
async def rokid_stream_active() -> JSONResponse:
    active_payload = streaming._read_active_rokid_session()
    session_id = str(active_payload.get("active_session_id") or active_payload.get("session_id") or "").strip()
    source = "active_rokid_session"
    if not session_id:
        session_id = streaming._find_latest_active_rokid_session_id() or ""
        source = "latest_rokid_session" if session_id else "none"
    if not session_id:
        return JSONResponse(status_code=200, content={"status": "not_found", "active": False, "session_id": None})
    response = streaming._build_active_rokid_response(session_id, source=source)
    if not response.get("active") and response.get("status") == "frontend_created_session":
        fallback_session_id = streaming._find_latest_active_rokid_session_id() or ""
        if fallback_session_id and fallback_session_id != session_id:
            response = streaming._build_active_rokid_response(fallback_session_id, source="latest_rokid_session")
        else:
            response = {"status": "not_found", "active": False, "session_id": None, "ignored_session_id": session_id, "ignored_reason": "frontend_created_session"}
    if response.get("active"):
        streaming._write_active_rokid_session(str(response.get("session_id") or session_id), input_mode=str(response.get("input_mode") or ""), reason=source)
    return JSONResponse(status_code=200, content=response)


@router.post("/stream/start")
async def stream_start(request: schemas.StreamStartRequest) -> JSONResponse:
    return await streaming._start_stream_session(request, route_kind="stream", allow_rokid=False)


@router.post("/rokid/stream/start")
async def rokid_stream_start(request: schemas.StreamStartRequest) -> JSONResponse:
    return await streaming._start_rokid_stream_session(request)


@router.post("/stream/{session_id}/live/ingest/start")
async def stream_live_ingest_start(session_id: str) -> JSONResponse:
    if not common._valid_session_id(session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    inactive = common._inactive_session_response(session_id)
    if inactive is not None:
        return inactive
    try:
        from harnesses.em2mem_online.streaming.pipeline.live_ingest import (
            choose_live_source_url,
            initialize_live_ingest_state,
            load_live_ingest_state,
            public_live_ingest_status_block,
            update_live_source_ingest,
        )
        from harnesses.em2mem_online.streaming.pipeline.live_rtmp import load_live_source
        from harnesses.em2mem_online.preprocess.task_queue import enqueue_live_ingest_task

        live_source = load_live_source(session_dir)
        if not live_source:
            return JSONResponse(status_code=409, content={"status": "error", "message": "live_source.json not found; start stream with input_mode=live_pusher_rtmp or web_webrtc_whip"})
        source_url = choose_live_source_url(live_source)
        if not source_url:
            return JSONResponse(status_code=409, content={"status": "error", "message": "live source has no pull URL"})
        live_input_mode = str(live_source.get("input_mode") or "live_pusher_rtmp")
        live_task_source = "srs_webrtc_whip" if live_input_mode == "web_webrtc_whip" else "srs_rtmp"
        state = load_live_ingest_state(session_dir)
        if str(state.get("status") or "") in {
            "queued",
            "starting",
            "waiting_stream",
            "waiting_rtmp_output",
            "waiting_keyframe",
            "running",
            "stopping",
        } and not state.get("stop_requested"):
            return JSONResponse(
                status_code=200,
                content={
                    "status": "already_running",
                    "session_id": session_id,
                    "stream_id": live_source.get("stream_id"),
                    "source_url": source_url,
                    "live_ingest": public_live_ingest_status_block(session_dir),
                },
            )
        task_path = enqueue_live_ingest_task(
            common.PROJECT_ROOT,
            session_id=session_id,
            stream_id=str(live_source.get("stream_id") or ""),
            source_url=source_url,
            source=live_task_source,
            input_mode=live_input_mode,
            reason="api_live_ingest_start",
            force=str(state.get("status") or "") in {"failed", "stopped"},
        )
        state = initialize_live_ingest_state(
            session_dir,
            stream_id=str(live_source.get("stream_id") or ""),
            source_url=source_url,
            frame_fps=float(os.getenv("EM2MEM_LIVE_INGEST_FRAME_FPS", "1") or 1),
            audio_segment_ms=int(os.getenv("EM2MEM_LIVE_INGEST_AUDIO_SEGMENT_MS", "1500") or 1500),
            source=live_task_source,
            input_mode=live_input_mode,
            status="queued",
        )
        state["task_id"] = task_path.stem
        from harnesses.em2mem_online.preprocess.io_utils import write_json_atomic

        write_json_atomic(session_dir / "stream" / "live_ingest_state.json", state)
        update_live_source_ingest(session_dir, ingest_status="queued", last_error=None)
        return JSONResponse(
            status_code=200,
            content={
                "status": "queued",
                "session_id": session_id,
                "stream_id": live_source.get("stream_id"),
                "task_id": task_path.stem,
                "task_path": str(task_path),
                "source_url": source_url,
                "live_ingest": public_live_ingest_status_block(session_dir),
            },
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc), "session_id": session_id})


@router.post("/stream/{session_id}/live/ingest/stop")
async def stream_live_ingest_stop(session_id: str) -> JSONResponse:
    if not common._valid_session_id(session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    try:
        from harnesses.em2mem_online.streaming.pipeline.live_ingest import request_live_ingest_stop

        state = request_live_ingest_stop(session_dir, reason="api_stop")
        stream_state = read_json(session_dir / "stream" / "stream_state.json", default={})
        stream_end_payload = None
        if isinstance(stream_state, dict) and streaming._is_rokid_stream_state(stream_state):
            end_status, end_payload = streaming._execute_stream_end(
                session_id,
                session_dir,
                schemas.StreamEndRequest(),
            )
            stream_end_payload = {
                "status_code": end_status,
                **end_payload,
            }
        return JSONResponse(
            status_code=200,
            content={
                "status": "stop_requested",
                "session_id": session_id,
                "live_ingest": state,
                "stream_end": stream_end_payload,
            },
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc), "session_id": session_id})


@router.post("/rokid/{session_id}/live/ingest/start")
async def rokid_live_ingest_start(session_id: str) -> JSONResponse:
    guard = streaming._require_rokid_session(session_id)
    if guard is not None:
        return guard
    return await stream_live_ingest_start(session_id)


@router.post("/rokid/{session_id}/live/ingest/stop")
async def rokid_live_ingest_stop(session_id: str) -> JSONResponse:
    guard = streaming._require_rokid_session(session_id)
    if guard is not None:
        return guard
    return await stream_live_ingest_stop(session_id)
