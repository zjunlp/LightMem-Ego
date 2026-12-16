import json
import os
import mimetypes
from pathlib import Path
from typing import Any
from typing import Optional
from uuid import uuid4
from fastapi import Body
from fastapi import File
from fastapi import Form
from fastapi import Header
from fastapi import UploadFile
from fastapi import Request as FastAPIRequest
from fastapi.responses import FileResponse
from fastapi.responses import JSONResponse
from fastapi.responses import Response
from starlette.concurrency import run_in_threadpool
from harnesses.em2mem_online.preprocess.io_utils import read_json
from harnesses.em2mem_online.preprocess.io_utils import write_status
from harnesses.em2mem_online.preprocess.text_normalization import normalize_user_visible_text_fields
from harnesses.em2mem_online.preprocess.task_queue import enqueue_evidence_task
from harnesses.em2mem_online.preprocess.task_queue import enqueue_memory_task
from harnesses.em2mem_online.preprocess.task_queue import enqueue_preprocess_task
from harnesses.em2mem_online.memory.view.demo_media import load_demo_media
from services.em2mem import common
from services.em2mem import schemas
from fastapi import APIRouter


router = APIRouter()


@router.post("/video-uploads")
async def upload_history_video(video: UploadFile = File(...), upload_id: str = Form(...)) -> JSONResponse:
    from harnesses.em2mem_online.streaming.video_upload import VideoUploadError
    try:
        result = await run_in_threadpool(common._video_upload_service().receive, video.file, video.filename, upload_id)
        return JSONResponse(status_code=200 if result["query_ready"] else 202, content=result)
    except VideoUploadError as exc:
        return JSONResponse(status_code=exc.status_code, content={"status":"error", "message":str(exc)})
    finally:
        await video.close()


@router.get("/video-uploads/{upload_id}")
async def history_video_upload_status(upload_id: str) -> JSONResponse:
    from harnesses.em2mem_online.streaming.video_upload import VideoUploadError
    try:
        return JSONResponse(content=await run_in_threadpool(common._video_upload_service().status, upload_id))
    except VideoUploadError as exc:
        return JSONResponse(status_code=exc.status_code, content={"status":"error", "message":str(exc)})


@router.post("/video-uploads/{upload_id}/resume")
async def resume_history_video_upload(upload_id: str) -> JSONResponse:
    from harnesses.em2mem_online.streaming.video_upload import VideoUploadError
    try:
        return JSONResponse(content=await run_in_threadpool(common._video_upload_service().resume, upload_id))
    except VideoUploadError as exc:
        return JSONResponse(status_code=exc.status_code, content={"status":"error", "message":str(exc)})


@router.on_event("startup")
async def recover_history_video_uploads():
    await run_in_threadpool(common._video_upload_service().recover)


@router.post("/memory-imports", status_code=202)
async def create_memory_import(request: FastAPIRequest, file: UploadFile = File(...),
                               format: str = Form("auto"), title: str = Form("")) -> JSONResponse:
    request_id = request.headers.get("X-Request-ID") or uuid4().hex
    try:
        result = await run_in_threadpool(common._memory_import_service().receive, file.file, file.filename or "memory.json", format, title)
        return JSONResponse(status_code=202, content=result, headers={"X-Request-ID": request_id})
    except Exception as exc:
        return common._memory_error_response(exc, request_id)
    finally:
        await file.close()


@router.get("/memory-imports/{task_id}")
async def memory_import_status(task_id: str, request: FastAPIRequest) -> JSONResponse:
    request_id = request.headers.get("X-Request-ID") or uuid4().hex
    try:
        result = await run_in_threadpool(common._memory_import_service().status, task_id)
        return JSONResponse(content=result, headers={"X-Request-ID": request_id})
    except Exception as exc:
        return common._memory_error_response(exc, request_id)


@router.on_event("startup")
async def recover_memory_imports():
    await run_in_threadpool(common._memory_import_service().recover)


@router.get("/session/{session_id}/memories/{memory_id}/export")
async def export_session_memory(session_id: str, memory_id: str, request: FastAPIRequest, format: str = "json") -> Response:
    request_id = request.headers.get("X-Request-ID") or uuid4().hex
    return await run_in_threadpool(common._memory_export_response, session_id, memory_id, format, request_id)


@router.get("/memories/{memory_id}/export")
async def export_memory_by_id(memory_id: str, request: FastAPIRequest, format: str = "json") -> Response:
    from harnesses.em2mem_online.memory.memory_transfer import MemoryTransferError
    request_id = request.headers.get("X-Request-ID") or uuid4().hex
    def find():
        if format != "json":
            return common._memory_error_response(MemoryTransferError(400, "unsupported_export_format", "Only JSON export is supported."), request_id)
        for session in common.ONLINE_SESSIONS_DIR.iterdir():
            if not session.is_dir() or session.is_symlink() or not common._valid_memory_session_id(session.name):
                continue
            response = common._memory_export_response(session.name, memory_id, format, request_id)
            if response.status_code == 200:
                return response
        return common._memory_error_response(MemoryTransferError(404, "memory_not_found", "Memory record not found."), request_id)
    return await run_in_threadpool(find)


@router.get("/memories/sessions")
@router.get("/memories/catalog")
async def get_memory_session_catalog(request: FastAPIRequest, cursor: str | None = None) -> JSONResponse:
    request_id = request.headers.get("X-Request-ID") or uuid4().hex
    from harnesses.em2mem_online.memory.view.catalog import LongTermMemoryCatalogService, MemoryCatalogError
    try:
        result = LongTermMemoryCatalogService(common.ONLINE_SESSIONS_DIR).load(cursor=cursor)
        response = JSONResponse(status_code=200, content=result.payload)
    except MemoryCatalogError as exc:
        response = JSONResponse(
            status_code=exc.status_code,
            content={"status": "error", "error": {"code": exc.code, "message": exc.message, "details": getattr(exc, "details", {})}},
        )
    response.headers["X-Request-ID"] = request_id
    return response


@router.get("/session/{session_id}/memories")
async def get_session_memories(session_id: str, request: FastAPIRequest) -> JSONResponse:
    request_id = request.headers.get("X-Request-ID") or uuid4().hex
    if not common._valid_memory_session_id(session_id):
        return common._memory_error_response(__import__("harnesses.em2mem_online.memory.edit.service", fromlist=["MemoryEditError"]).MemoryEditError(400, "invalid_session_id", "Session ID 格式非法"), request_id)
    from harnesses.em2mem_online.memory.view.service import LongTermMemoryViewService
    try:
        result = LongTermMemoryViewService(common.ONLINE_SESSIONS_DIR, session_id).load()
        response = JSONResponse(status_code=200, content=result.payload)
    except Exception as exc:
        response = common._memory_error_response(exc, request_id)
    response.headers["X-Request-ID"] = request_id
    return response


@router.put("/session/{session_id}/memories/30sec")
async def update_session_memories_30sec(session_id: str, request: FastAPIRequest, body: dict[str, Any] = Body(...), idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")) -> JSONResponse:
    request_id = request.headers.get("X-Request-ID") or uuid4().hex
    from harnesses.em2mem_online.memory.edit.service import MemoryEditError, MemoryEditService
    if not common._valid_memory_session_id(session_id):
        return common._memory_error_response(MemoryEditError(400, "invalid_session_id", "Session ID 格式非法"), request_id)
    if not idempotency_key:
        return common._memory_error_response(MemoryEditError(400, "invalid_idempotency_key", "Idempotency-Key 格式无效"), request_id)
    try:
        service = MemoryEditService(common.ONLINE_SESSIONS_DIR, session_id, project_root=common.PROJECT_ROOT)
        result = await run_in_threadpool(service.update, body, idempotency_key)
        response = JSONResponse(status_code=result.status_code, content=result.payload)
    except Exception as exc:
        response = common._memory_error_response(exc, request_id)
    response.headers["X-Request-ID"] = request_id
    return response


@router.post("/session/{session_id}/memories/30sec/rollback")
async def rollback_session_memories_30sec(session_id: str, request: FastAPIRequest, body: dict[str, Any] = Body(...), idempotency_key: str | None = Header(default=None, alias="Idempotency-Key")) -> JSONResponse:
    request_id = request.headers.get("X-Request-ID") or uuid4().hex
    from harnesses.em2mem_online.memory.edit.service import MemoryEditError, MemoryEditService
    if not common._valid_memory_session_id(session_id):
        return common._memory_error_response(MemoryEditError(400, "invalid_session_id", "Session ID 格式非法"), request_id)
    if not idempotency_key:
        return common._memory_error_response(MemoryEditError(400, "invalid_idempotency_key", "Idempotency-Key 格式无效"), request_id)
    try:
        service = MemoryEditService(common.ONLINE_SESSIONS_DIR, session_id, project_root=common.PROJECT_ROOT)
        result = await run_in_threadpool(service.rollback, body, idempotency_key)
        response = JSONResponse(status_code=result.status_code, content=result.payload)
    except Exception as exc:
        response = common._memory_error_response(exc, request_id)
    response.headers["X-Request-ID"] = request_id
    return response


@router.get("/session/{session_id}/memory-graph")
async def get_session_memory_graph(session_id: str, request: FastAPIRequest, scale: str = "30sec") -> Response:
    request_id = request.headers.get("X-Request-ID") or uuid4().hex
    from harnesses.em2mem_online.memory.view.graph_service import LongTermMemoryGraphService
    from harnesses.em2mem_online.memory.view.graph_service import MemoryGraphError
    if not common._valid_memory_session_id(session_id):
        return common._memory_error_response(MemoryGraphError(400, "invalid_session_id", "Session ID 格式非法"), request_id)
    try:
        result = LongTermMemoryGraphService(common.ONLINE_SESSIONS_DIR, session_id).load(scale, request.headers.get("If-None-Match"))
        response = Response(status_code=304) if result.not_modified else JSONResponse(status_code=200, content=result.payload)
        response.headers["ETag"] = result.etag
    except Exception as exc:
        response = common._memory_error_response(exc, request_id)
    response.headers["X-Request-ID"] = request_id
    return response


@router.post("/session/{session_id}/append_memory_incremental")
async def append_memory_incremental(session_id: str, request: schemas.AppendMemoryIncrementalRequest) -> JSONResponse:
    from harnesses.em2mem_online.memory.incremental import IncrementalMemoryAppender
    from harnesses.em2mem_online.streaming.pipeline.runtime_state import refresh_session_pipeline_state

    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    if not request.append_ready_episodes and not request.episode_ids:
        return JSONResponse(status_code=400, content={"status": "error", "message": "append_ready_episodes=false requires episode_ids"})
    try:
        result = IncrementalMemoryAppender(
            session_id=session_id,
            sessions_root=common.ONLINE_SESSIONS_DIR,
            project_root=common.PROJECT_ROOT,
        ).append_ready_episodes(
            episode_ids=request.episode_ids,
            force=request.force,
            skip_graph_semantic=request.skip_graph_semantic,
        )
        refresh_session_pipeline_state(session_dir)
        return JSONResponse(status_code=200, content=result.to_dict())
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.post("/session/{session_id}/refresh_pipeline_state")
async def refresh_pipeline_state_api(session_id: str) -> JSONResponse:
    from harnesses.em2mem_online.streaming.pipeline.runtime_state import refresh_session_pipeline_state

    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    state = refresh_session_pipeline_state(session_dir)
    return JSONResponse(status_code=200, content={"status": "ok", "session_id": session_id, "pipeline_state": state})


@router.get("/query_task/{task_id}")
async def query_task_status(task_id: str, http_request: FastAPIRequest = None, compact: bool = False) -> JSONResponse:
    found = common._find_query_task(task_id)
    if found is None:
        return JSONResponse(
            status_code=200,
            content={
                "status": "not_found",
                "task_id": task_id,
                "message": "query task not found or expired",
            },
        )
    state_key, path, payload = found
    payload = dict(payload or {})
    if state_key == "query_in_progress":
        try:
            progress = read_json(common.PROJECT_ROOT / "online_tasks" / "query_progress" / f"{task_id}.json", default=None)
        except (FileNotFoundError, json.JSONDecodeError):
            progress = None
        if isinstance(progress, dict):
            payload["progress"] = progress
    if state_key == "query_aborted":
        payload.setdefault("status", "cancelled" if payload.get("error_type") == "cancelled" else "aborted")
        payload.setdefault("message", "query task was cancelled or aborted")
    elif payload.get("status") == "cancelled":
        payload.setdefault("message", "query task was cancelled because a new active stream session started")
    elif state_key == "query_done" and "result" not in payload:
        payload["status"] = "not_found"
        payload["message"] = "query task result is missing or expired"
    elif state_key == "query_done" and isinstance(payload.get("result"), dict):
        result = payload["result"]
        for key in (
            "answer",
            "answer_text",
            "timestamps",
            "evidence_frames",
            "latency",
            "stream_context",
            *common.ANSWER_AUDIO_RESPONSE_KEYS,
        ):
            if key in result and key not in payload:
                payload[key] = result[key]
        payload.setdefault("result_status", result.get("status"))
        payload.setdefault("response_mode", result.get("response_mode", "legacy"))
    payload["queue_state"] = state_key
    payload["task_path"] = str(path)
    requested_session_id = str(payload.get("session_id") or ((payload.get("result") or {}).get("session_id") if isinstance(payload.get("result"), dict) else "") or "")
    if requested_session_id:
        payload = common._augment_evidence_frames_for_response(
            payload,
            requested_session_id,
            api_base_url=common._api_base_url(http_request),
        )
    if compact:
        payload = common._compact_query_task_payload(payload)
    return JSONResponse(status_code=200, content=normalize_user_visible_text_fields(payload))


@router.get("/task/query/{task_id}")
async def query_task_status_alias(task_id: str, http_request: FastAPIRequest = None, compact: bool = False) -> JSONResponse:
    return await query_task_status(task_id, http_request, compact)


@router.get("/session/{session_id}/status")
async def session_status(session_id: str) -> JSONResponse:
    if not common._valid_memory_session_id(session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
    status_path = common.ONLINE_SESSIONS_DIR / session_id / "status.json"
    if not status_path.exists():
        return JSONResponse(
            status_code=404,
            content={"status": "error", "message": f"status.json not found for session {session_id}"},
        )
    payload = read_json(status_path, default={})
    if payload.get("session_kind") == "imported_memory":
        config = read_json(common.ONLINE_SESSIONS_DIR / session_id / "em2mem/memory_config.json", default={})
        payload["memory_version"] = config.get("latest_ready_memory_version") or config.get("memory_version")
    return JSONResponse(status_code=200, content=payload)


@router.get("/session/{session_id}/demo-media")
def session_demo_media(session_id: str) -> JSONResponse:
    try:
        payload, _ = load_demo_media(common.ONLINE_SESSIONS_DIR, session_id)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"status": "error", "message": str(exc)})
    except FileNotFoundError as exc:
        return JSONResponse(status_code=404, content={"status": "error", "message": str(exc)})
    return JSONResponse(content=payload)


@router.get("/session/{session_id}/demo-video", response_model=None)
def session_demo_video(session_id: str, v: Optional[str] = None):
    try:
        payload, video = load_demo_media(common.ONLINE_SESSIONS_DIR, session_id)
    except ValueError as exc:
        return JSONResponse(status_code=400, content={"status": "error", "message": str(exc)})
    except FileNotFoundError as exc:
        return JSONResponse(status_code=404, content={"status": "error", "message": str(exc)})
    if video is None:
        return JSONResponse(status_code=404, content={"status": "error", "message": payload["reason"]})
    if v is not None and v != payload["video_version"]:
        return JSONResponse(status_code=409, content={"status": "error", "message": "视频已更新，请重新载入后继续播放"},
                            headers={"Cache-Control": "no-store"})
    return FileResponse(video, media_type="video/mp4", headers={
        "Cache-Control": "private, max-age=31536000, immutable" if v else "no-cache",
    })


@router.get("/session/{session_id}/file", response_model=None)
async def session_file(session_id: str, path: str):
    if not common._valid_session_id(session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    rel_path = Path(path)
    if rel_path.is_absolute() or any(part == ".." for part in rel_path.parts):
        return JSONResponse(status_code=400, content={"status": "error", "message": "path must be a safe relative path"})
    if rel_path.suffix.lower() not in common.ALLOWED_SESSION_FILE_SUFFIXES:
        return JSONResponse(status_code=403, content={"status": "error", "message": "file type is not allowed"})
    try:
        session_root = session_dir.resolve()
        target_path = (session_dir / rel_path).resolve()
        target_path.relative_to(session_root)
    except Exception:
        return JSONResponse(status_code=403, content={"status": "error", "message": "path escapes session directory"})
    if not target_path.exists() or not target_path.is_file():
        return JSONResponse(status_code=404, content={"status": "error", "message": "file not found"})
    media_type = mimetypes.guess_type(target_path.name)[0] or "application/octet-stream"
    return FileResponse(target_path, media_type=media_type)


@router.get("/session/{session_id}/interaction_cache")
async def interaction_cache_status(session_id: str) -> JSONResponse:
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    try:
        from harnesses.em2mem_online.query.interaction_cache import get_interaction_cache_summary

        return JSONResponse(status_code=200, content=get_interaction_cache_summary(session_dir, session_id))
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.post("/session/{session_id}/clear_interaction_cache")
async def clear_session_interaction_cache(session_id: str) -> JSONResponse:
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    try:
        from harnesses.em2mem_online.query.interaction_cache import clear_interaction_cache

        summary = clear_interaction_cache(session_dir, session_id)
        return JSONResponse(status_code=200, content={"status": "ok", "cache": summary})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.get("/session/{session_id}/current")
async def current_status(session_id: str) -> JSONResponse:
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    try:
        from harnesses.em2mem_online.memory.current.mcur_store import MCurStore

        return JSONResponse(status_code=200, content={"status": "ok", **MCurStore(session_dir).summary(limit=5)})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.post("/session/{session_id}/clear_current")
async def clear_current(session_id: str) -> JSONResponse:
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    try:
        from harnesses.em2mem_online.memory.current.mcur_store import MCurStore

        state = MCurStore(session_dir).clear()
        return JSONResponse(status_code=200, content={"status": "ok", "session_id": session_id, "state": state})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.post("/session/{session_id}/build_current_from_stream")
async def build_current_from_stream(session_id: str, request: Optional[schemas.BuildCurrentFromStreamRequest] = None) -> JSONResponse:
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    try:
        from harnesses.em2mem_online.memory.current.mcur_updater import MCurUpdater

        req = request or schemas.BuildCurrentFromStreamRequest()
        state = MCurUpdater(session_dir).update_from_existing_stream(
            force=bool(req.force),
            limit_chunks=req.limit_chunks,
        )
        return JSONResponse(status_code=200, content={"status": "ok", "session_id": session_id, "state": state})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.get("/session/{session_id}/short_term")
async def short_term_status(session_id: str) -> JSONResponse:
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    try:
        from harnesses.em2mem_online.memory.short_term.mst_store import MSTStore
        from harnesses.em2mem_online.memory.short_term.refine_status import write_refine_status

        store = MSTStore(session_dir)
        state = store.get_state()
        archive_state = store.get_archive_state()
        _, refine_state_path = write_refine_status(store)
        refine_state = read_json(refine_state_path, default={})
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "session_id": session_id,
                "short_term_ready": store.is_ready(),
                "mst_version": state.get("mst_version"),
                "archive_version": state.get("archive_version"),
                "event_count": state.get("event_count"),
                "active_event_count": state.get("active_event_count"),
                "archive_event_count": state.get("archive_event_count"),
                "refined_event_count": archive_state.get("refined_event_count"),
                "pending_event_count": refine_state.get("pending_event_count"),
                "ready_30s_window_count": refine_state.get("ready_30s_window_count"),
                "last_processed_time": state.get("last_processed_time"),
                "recent_events": store.get_recent_events(limit=5),
                "state": state,
                "archive_state": archive_state,
                "refine_state": refine_state,
            },
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.post("/session/{session_id}/clear_short_term")
async def clear_short_term(session_id: str, request: Optional[schemas.ClearShortTermRequest] = None) -> JSONResponse:
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    try:
        from harnesses.em2mem_online.memory.short_term.mst_store import MSTStore

        clear_archive = bool(request.clear_archive) if request is not None else False
        store = MSTStore(session_dir)
        state = store.clear(clear_archive=clear_archive)
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "session_id": session_id,
                "clear_archive": clear_archive,
                "state": state,
                "archive_state": store.get_archive_state(),
            },
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.post("/session/{session_id}/refine_short_term")
async def refine_short_term(session_id: str, request: schemas.RefineShortTermRequest) -> JSONResponse:
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    backend = (request.backend or "mock").strip().lower()
    if backend not in {"mock", "openai"}:
        return JSONResponse(status_code=400, content={"status": "error", "message": "backend must be mock or openai"})
    try:
        from scripts.refine_mst_micro_events import refine_session

        result = refine_session(
            session_id=session_id,
            sessions_root=common.ONLINE_SESSIONS_DIR,
            backend=backend,
            limit_events=max(0, int(request.limit_events)),
            event_id=request.event_id,
            force_refine=bool(request.force_refine),
            verbose=False,
        )
        return JSONResponse(status_code=200, content={"status": "ok", **result})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.get("/session/{session_id}/short_term/refine_status")
async def short_term_refine_status(session_id: str) -> JSONResponse:
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    try:
        from harnesses.em2mem_online.memory.short_term.mst_store import MSTStore
        from harnesses.em2mem_online.memory.short_term.refine_status import write_refine_status

        store = MSTStore(session_dir)
        windows_path, refine_state_path = write_refine_status(store)
        refine_state = read_json(refine_state_path, default={})
        windows = read_json(windows_path, default=[])
        ready_windows = [window for window in windows if isinstance(window, dict) and window.get("ready_for_30s_episodic")]
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "session_id": session_id,
                "mst_state": store.get_state(),
                "archive_state": store.get_archive_state(),
                "refine_state": refine_state,
                "ready_30s_window_count": len(ready_windows),
                "not_ready_30s_window_count": max(0, len(windows) - len(ready_windows)) if isinstance(windows, list) else 0,
                "ready_windows": ready_windows[:20],
                "refined_ready_windows_path": str(windows_path),
                "refine_state_path": str(refine_state_path),
            },
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.post("/session/{session_id}/consolidate_short_term")
async def consolidate_short_term(session_id: str, request: schemas.ConsolidateShortTermRequest) -> JSONResponse:
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    backend = (request.backend or "openai").strip().lower()
    if backend not in {"openai", "rule", "mock"}:
        return JSONResponse(status_code=400, content={"status": "error", "message": "backend must be openai, rule, or mock"})
    try:
        from harnesses.em2mem_online.memory.mst_to_em2mem import consolidate_short_term_to_em2mem

        result = consolidate_short_term_to_em2mem(
            session_id=session_id,
            sessions_root=common.ONLINE_SESSIONS_DIR,
            backend=backend,
            update_em2mem=bool(request.update_em2mem),
            force=bool(request.force),
            limit_windows=request.limit_windows,
            verbose=False,
        )
        return JSONResponse(status_code=200, content={"status": "ok", **result})
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.post("/session/{session_id}/preprocess")
async def start_preprocess(session_id: str) -> JSONResponse:
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    input_video = session_dir / "input.mp4"
    if not input_video.exists():
        return JSONResponse(
            status_code=404,
            content={"status": "error", "message": f"input.mp4 not found for session {session_id}"},
        )

    task_path = enqueue_preprocess_task(
        project_root=common.PROJECT_ROOT,
        session_id=session_id,
        force=common._env_bool("EM2MEM_FORCE_PREPROCESS", False),
    )
    write_status(
        session_dir=session_dir,
        session_id=session_id,
        status="processing",
        stage="preprocess_queued",
        progress=5,
        error=None,
    )
    return JSONResponse(
        status_code=202,
        content={"status": "queued", "session_id": session_id, "task_path": str(task_path)},
    )


@router.post("/session/{session_id}/build_evidence")
async def build_evidence(session_id: str) -> JSONResponse:
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    session_30sec_path = session_dir / "preprocess" / "session_30sec.json"
    if not session_30sec_path.exists():
        return JSONResponse(
            status_code=404,
            content={"status": "error", "message": f"preprocess/session_30sec.json not found for session {session_id}"},
        )

    task_path = enqueue_evidence_task(
        project_root=common.PROJECT_ROOT,
        session_id=session_id,
        force=common._env_bool("EM2MEM_FORCE_EVIDENCE", False),
        backend=os.getenv("EM2MEM_EVIDENCE_CAPTION_BACKEND"),
    )
    write_status(
        session_dir=session_dir,
        session_id=session_id,
        status="processing",
        stage="evidence_queued",
        progress=60,
        error=None,
    )
    return JSONResponse(
        status_code=202,
        content={"status": "queued", "session_id": session_id, "task_path": str(task_path)},
    )


@router.post("/session/{session_id}/build_memory")
async def build_memory(session_id: str) -> JSONResponse:
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    mode = common._pipeline_mode()
    mst_ready = (session_dir / "captions" / "mst_session_30sec_captioned.json").exists() and (session_dir / "evidence" / "mst_session_evidence.json").exists()
    legacy_ready = (session_dir / "captions" / "session_30sec_captioned.json").exists() and (session_dir / "evidence" / "session_evidence.json").exists()
    allow_legacy_fallback = common._env_bool("EM2MEM_ALLOW_LEGACY_EVIDENCE_FALLBACK", False)
    if mode == "legacy":
        source = "legacy_evidence"
        required_ok = legacy_ready
        missing_msg = f"legacy captions/session_30sec_captioned.json or evidence/session_evidence.json not found for session {session_id}"
    elif mode == "hybrid":
        source = "auto"
        required_ok = mst_ready or legacy_ready
        missing_msg = f"neither MST nor legacy 30s evidence exists for session {session_id}"
    else:
        source = "auto"
        required_ok = mst_ready or (allow_legacy_fallback and legacy_ready)
        missing_msg = f"MST captions/mst_session_30sec_captioned.json or evidence/mst_session_evidence.json not found for session {session_id}; waiting for mst_consolidation"
    if not required_ok:
        return JSONResponse(
            status_code=404,
            content={"status": "error", "message": missing_msg, "pipeline_mode": mode},
        )

    task_path = enqueue_memory_task(
        project_root=common.PROJECT_ROOT,
        session_id=session_id,
        force=common._env_bool("EM2MEM_FORCE_MEMORY", False),
        skip_visual_embedding=common._env_bool("EM2MEM_SKIP_VISUAL_EMBEDDING", True),
        skip_semantic=common._env_bool("EM2MEM_SKIP_SEMANTIC_MEMORY", False),
        source=source,
        update_mode="incremental_append" if source in {"auto", "mst_episodic"} else None,
        append_ready_episodes=True if source in {"auto", "mst_episodic"} else None,
    )
    write_status(
        session_dir=session_dir,
        session_id=session_id,
        status="processing",
        stage="memory_queued",
        progress=90,
        error=None,
    )
    return JSONResponse(
        status_code=202,
        content={"status": "queued", "session_id": session_id, "task_path": str(task_path)},
    )
