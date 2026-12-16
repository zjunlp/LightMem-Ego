import json
import os
from datetime import datetime
from datetime import timezone
from typing import Any
from typing import Optional
from uuid import uuid4
from fastapi import Body
from fastapi import File
from fastapi import Form
from fastapi import Header
from fastapi import UploadFile
from fastapi import Request as FastAPIRequest
from fastapi.responses import JSONResponse
from fastapi.responses import StreamingResponse
from harnesses.em2mem_online.preprocess.io_utils import read_json
from harnesses.em2mem_online.preprocess.io_utils import utc_now_iso
from harnesses.em2mem_online.preprocess.io_utils import write_status
from harnesses.em2mem_online.preprocess.task_queue import enqueue_preprocess_task
from harnesses.em2mem_online.preprocess.task_queue import enqueue_stream_asr_task
from services.em2mem import common
from api.em2mem import questions
from services.em2mem import schemas
from services.em2mem import streaming
from fastapi import APIRouter


router = APIRouter()


@router.post("/stream/{session_id}/end")
async def stream_end(session_id: str, request: schemas.StreamEndRequest) -> JSONResponse:
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    status_code, payload = streaming._execute_stream_end(session_id, session_dir, request)
    return JSONResponse(status_code=status_code, content=payload)


@router.get("/stream/{session_id}/preview")
async def stream_preview(session_id: str) -> JSONResponse:
    if not common._valid_session_id(session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    try:
        from harnesses.em2mem_online.streaming.pipeline.frame_stream import public_frame_stream_status_block
        from harnesses.em2mem_online.streaming.pipeline.rokid_ingest import public_rokid_status_block

        stream_state = read_json(session_dir / "stream" / "stream_state.json", default={})
        if not isinstance(stream_state, dict):
            stream_state = {}
        input_mode = stream_state.get("input_mode")
        frame_stream = public_frame_stream_status_block(session_dir, input_mode=input_mode)
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "session_id": session_id,
                "input_mode": input_mode,
                "stream_status": stream_state.get("status"),
                "frame_stream": frame_stream,
                "rokid": public_rokid_status_block(session_dir, input_mode=input_mode),
                "can_ask": bool(frame_stream.get("mcur_ready")),
            },
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.get("/stream/{session_id}/status")
async def stream_status(session_id: str) -> JSONResponse:
    if not common._valid_session_id(session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    try:
        from harnesses.em2mem_online.memory.short_term.stream_chunk_manager import StreamChunkManager
        from harnesses.em2mem_online.streaming.pipeline.stream_status import build_stream_status

        StreamChunkManager(session_dir).reconcile_stream_upload_chunks()
        return JSONResponse(status_code=200, content=build_stream_status(common.PROJECT_ROOT, session_dir))
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.post("/rokid/{session_id}/audio_question")
async def rokid_audio_question(
    session_id: str,
    request: FastAPIRequest,
    audio: Optional[UploadFile] = File(default=None),
    duration_ms: Optional[int] = Form(default=None),
    sample_rate: Optional[int] = Form(default=None),
    channels: Optional[int] = Form(default=None),
    sample_width: Optional[int] = Form(default=None),
    encoding: Optional[str] = Form(default=None),
    audio_format: Optional[str] = Form(default=None, alias="format"),
    mode: Optional[str] = Form(default="async"),
    retrieval_mode: str = Form(default="auto"),
    memory_mode: str = Form(default="auto"),
    top_k: int = Form(default=5),
    use_current: Optional[bool] = Form(default=True),
    use_image_evidence: Any = Form(default="auto"),
    max_image_evidence: Optional[int] = Form(default=9),
    use_interaction_cache: bool = Form(default=True),
    debug_router: bool = Form(default=True),
    long_term_retrieval_scheme: Optional[str] = Form(default=None),
    retrieval_scheme: Optional[str] = Form(default=None),
    client_source: str = Form(default="glasses"),
    input_method: str = Form(default="voice"),
    answer_tts: bool = Form(default=False),
) -> JSONResponse:
    return await questions.stream_audio_question(
        session_id=session_id,
        request=request,
        audio=audio,
        duration_ms=duration_ms,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        encoding=encoding,
        audio_format=audio_format,
        mode=mode,
        retrieval_mode=retrieval_mode,
        memory_mode=memory_mode,
        top_k=top_k,
        use_current=use_current,
        use_image_evidence=use_image_evidence,
        max_image_evidence=max_image_evidence,
        use_interaction_cache=use_interaction_cache,
        debug_router=debug_router,
        long_term_retrieval_scheme=long_term_retrieval_scheme,
        retrieval_scheme=retrieval_scheme,
        client_source=client_source,
        input_method=input_method,
        answer_tts=answer_tts,
    )


@router.post("/rokid/{session_id}/audio_question/stream", response_model=None)
async def rokid_audio_question_stream(
    session_id: str,
    audio: Optional[UploadFile] = File(default=None),
    duration_ms: Optional[int] = Form(default=None),
    sample_rate: Optional[int] = Form(default=None),
    channels: Optional[int] = Form(default=None),
    sample_width: Optional[int] = Form(default=None),
    encoding: Optional[str] = Form(default=None),
    audio_format: Optional[str] = Form(default=None, alias="format"),
    retrieval_mode: str = Form(default="auto"),
    memory_mode: str = Form(default="auto"),
    top_k: int = Form(default=5),
    use_current: Optional[bool] = Form(default=True),
    use_image_evidence: Any = Form(default="auto"),
    max_image_evidence: Optional[int] = Form(default=9),
    use_interaction_cache: bool = Form(default=True),
    debug_router: bool = Form(default=True),
    client_source: str = Form(default="glasses"),
    input_method: str = Form(default="voice"),
    answer_tts: bool = Form(default=False),
) -> StreamingResponse:
    return await questions.stream_audio_question_stream(
        session_id=session_id,
        audio=audio,
        duration_ms=duration_ms,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        encoding=encoding,
        audio_format=audio_format,
        retrieval_mode=retrieval_mode,
        memory_mode=memory_mode,
        top_k=top_k,
        use_current=use_current,
        use_image_evidence=use_image_evidence,
        max_image_evidence=max_image_evidence,
        use_interaction_cache=use_interaction_cache,
        debug_router=debug_router,
        client_source=client_source,
        input_method=input_method,
        answer_tts=answer_tts,
    )


@router.get("/rokid/{session_id}/status")
async def rokid_status(session_id: str) -> JSONResponse:
    guard = streaming._require_rokid_session(session_id)
    if guard is not None:
        return guard
    return await stream_status(session_id)


@router.get("/stream/{session_id}/missing_chunks")
async def stream_missing_chunks(session_id: str) -> JSONResponse:
    if not common._valid_session_id(session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    try:
        from harnesses.em2mem_online.memory.short_term.stream_chunk_manager import StreamChunkManager

        manager = StreamChunkManager(session_dir)
        manager.reconcile_stream_upload_chunks()
        summary = manager.summary()
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "session_id": session_id,
                "missing_chunks": summary.get("missing_chunks", []),
                "retry_required_chunks": summary.get("retry_required_chunks", []),
                "conflict_chunks": summary.get("conflict_chunks", []),
                "waiting_chunks": summary.get("waiting_chunks", []),
            },
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.get("/stream/{session_id}/metrics")
async def stream_metrics(session_id: str) -> JSONResponse:
    if not common._valid_session_id(session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    try:
        from harnesses.em2mem_online.streaming.pipeline.stream_timeline import build_stream_metrics

        return JSONResponse(status_code=200, content=build_stream_metrics(common.PROJECT_ROOT, session_dir))
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.get("/stream/{session_id}/timeline")
async def stream_timeline(
    session_id: str,
    limit: int = 100,
    event_type: Optional[str] = None,
    chunk_index: Optional[int] = None,
) -> JSONResponse:
    if not common._valid_session_id(session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    try:
        from harnesses.em2mem_online.streaming.pipeline.stream_timeline import read_timeline_events

        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "session_id": session_id,
                "events": read_timeline_events(session_dir, limit=limit, event_type=event_type, chunk_index=chunk_index),
            },
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.post("/stream/{session_id}/retry_chunk")
async def stream_retry_chunk(session_id: str, request_body: Optional[dict[str, Any]] = Body(default=None)) -> JSONResponse:
    if request_body is None:
        return JSONResponse(
            status_code=400,
            content={
                "status": "error",
                "message": "missing request body; expected JSON with required integer field 'chunk_index'",
                "required_body": {"chunk_index": 0, "force": False},
                "hint": "call GET /stream/{session_id}/missing_chunks first and retry an index from retry_required_chunks or missing_chunks",
            },
        )
    if "chunk_index" not in request_body:
        return JSONResponse(
            status_code=400,
            content={
                "status": "error",
                "message": "missing required field: chunk_index",
                "required_body": {"chunk_index": 0, "force": False},
                "hint": "call GET /stream/{session_id}/missing_chunks first and retry an index from retry_required_chunks or missing_chunks",
            },
        )
    try:
        request = schemas.StreamRetryChunkRequest(
            chunk_index=int(request_body.get("chunk_index")),
            force=bool(request_body.get("force", False)),
        )
    except Exception as exc:
        return JSONResponse(
            status_code=400,
            content={
                "status": "error",
                "message": f"invalid retry_chunk body: {exc}",
                "required_body": {"chunk_index": 0, "force": False},
            },
        )
    if not common._valid_session_id(session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    inactive = common._inactive_session_response(session_id)
    if inactive is not None:
        return inactive
    try:
        from harnesses.em2mem_online.preprocess.task_queue import enqueue_stream_asr_task, enqueue_stream_chunk_task, enqueue_stream_upload_task
        from harnesses.em2mem_online.streaming.pipeline.backpressure import compute_backpressure
        from harnesses.em2mem_online.memory.short_term.stream_chunk_manager import StreamChunkManager

        manager = StreamChunkManager(session_dir)
        reconcile_result = manager.reconcile_stream_upload_chunks()
        if reconcile_result.get("recovered_count"):
            print(
                f"[stream_retry] reconciled orphan uploads session_id={session_id} "
                f"recovered_count={reconcile_result.get('recovered_count')}",
                flush=True,
            )
        def _retry_mutation(state: dict[str, Any]) -> dict[str, Any]:
            upload_chunks = [dict(item) for item in state.get("upload_chunks", state.get("received_chunks", [])) or [] if isinstance(item, dict)]
            upload = next(
                (
                    item
                    for item in upload_chunks
                    if int(item.get("upload_chunk_index", item.get("chunk_index", -1))) == int(request.chunk_index)
                ),
                None,
            )
            if upload is None:
                missing = set(int(x) for x in state.get("missing_chunks", []) or [] if str(x).lstrip("-").isdigit())
                missing.add(int(request.chunk_index))
                state["missing_chunks"] = sorted(missing)
                return {
                    "error_status": 404,
                    "status": "error",
                    "message": "chunk file is not registered; frontend should upload it again",
                    "frontend_should_reupload_chunk": True,
                }
            conflicts = state.get("conflict_chunks", []) or []
            if any(isinstance(item, dict) and int(item.get("upload_chunk_index", -1)) == int(request.chunk_index) for item in conflicts):
                return {"error_status": 409, "status": "conflict", "conflict_chunks": conflicts}
            upload_path = session_dir / str(upload.get("path") or "")
            if not upload_path.exists():
                missing = set(int(x) for x in state.get("missing_chunks", []) or [] if str(x).lstrip("-").isdigit())
                missing.add(int(request.chunk_index))
                state["missing_chunks"] = sorted(missing)
                return {
                    "error_status": 404,
                    "status": "error",
                    "message": "chunk file is missing; frontend should upload it again",
                    "frontend_should_reupload_chunk": True,
                }

            created_tasks: list[str] = []
            existing_tasks: list[str] = []
            now = utc_now_iso()
            processing_chunks = [dict(item) for item in upload.get("processing_chunks", []) or [] if isinstance(item, dict)]
            if processing_chunks:
                updated_processing = []
                for proc in state.get("processing_chunks", []) or []:
                    if not isinstance(proc, dict):
                        continue
                    proc = dict(proc)
                    if int(proc.get("source_upload_chunk_index", proc.get("upload_chunk_index", -1))) != int(request.chunk_index):
                        updated_processing.append(proc)
                        continue
                    proc_status = str(proc.get("status") or "")
                    proc_index = int(proc.get("proc_index", proc.get("chunk_index", 0)))
                    if proc_status == "processed" and not request.force:
                        updated_processing.append(proc)
                        continue
                    active = common._find_active_stream_task(
                        session_id=session_id,
                        task_type="stream_chunk",
                        match_fields={"proc_index": proc_index},
                    )
                    if active is not None:
                        state_key, task_path, _payload = active
                        proc["task_id"] = task_path.stem
                        proc["task_path"] = str(task_path)
                        if state_key.endswith("_queued"):
                            proc["status"] = "queued"
                        elif state_key.endswith("_in_progress"):
                            proc["status"] = "processing"
                        elif state_key.endswith("_done"):
                            proc["status"] = "processed"
                        existing_tasks.append(str(task_path))
                        updated_processing.append(proc)
                        continue
                    if proc_status == "failed" or request.force:
                        proc["status"] = "queued"
                        proc["error"] = None
                        proc["forced_retry"] = bool(request.force)
                        proc["retry_queued_at"] = now
                        task_path = enqueue_stream_chunk_task(
                            project_root=common.PROJECT_ROOT,
                            session_id=session_id,
                            stream_id=str(state.get("stream_id") or ""),
                            chunk_id=str(proc.get("chunk_id") or proc.get("processing_chunk_id") or ""),
                            chunk_index=proc_index,
                            proc_index=proc_index,
                            upload_chunk_index=int(request.chunk_index),
                            source_upload_chunk_id=str(upload.get("upload_chunk_id") or upload.get("chunk_id") or ""),
                            chunk_path=str(proc.get("path") or ""),
                            start_time=float(proc.get("start_time") or 0.0),
                            end_time=float(proc.get("end_time") or 0.0),
                            duration=float(proc.get("duration") or 0.0),
                            checksum=str(proc.get("checksum") or upload.get("checksum") or ""),
                            force=True,
                        )
                        proc["task_id"] = task_path.stem
                        proc["task_path"] = str(task_path)
                        created_tasks.append(str(task_path))
                    updated_processing.append(proc)
                state["processing_chunks"] = updated_processing
                upload["processing_chunks"] = [
                    dict(item)
                    for item in updated_processing
                    if isinstance(item, dict)
                    and int(item.get("source_upload_chunk_index", item.get("upload_chunk_index", -1))) == int(request.chunk_index)
                ]
                if request.force or str(upload.get("asr_status") or "") == "failed":
                    active_asr = common._find_active_stream_task(
                        session_id=session_id,
                        task_type="stream_asr",
                        match_fields={"upload_chunk_index": int(request.chunk_index)},
                    )
                    if active_asr is not None:
                        _state_key, task_path, _payload = active_asr
                        upload["asr_task_id"] = task_path.stem
                        upload["asr_task_path"] = str(task_path)
                        existing_tasks.append(str(task_path))
                    else:
                        task_path = enqueue_stream_asr_task(
                            project_root=common.PROJECT_ROOT,
                            session_id=session_id,
                            stream_id=str(state.get("stream_id") or ""),
                            upload_chunk_id=str(upload.get("upload_chunk_id") or upload.get("chunk_id") or ""),
                            upload_chunk_index=int(request.chunk_index),
                            upload_chunk_path=str(upload.get("path") or ""),
                            processing_chunks=processing_chunks,
                            global_start_time=float(upload.get("stream_start_time", processing_chunks[0].get("start_time", 0.0)) or 0.0),
                            global_end_time=float(upload.get("stream_end_time", processing_chunks[-1].get("end_time", 0.0)) or 0.0),
                            asr_backend=os.getenv("EM2MEM_STREAM_ASR_BACKEND", "whisperx"),
                            reason="retry_chunk",
                            force=True,
                        )
                        upload["asr_status"] = "queued"
                        upload["asr_task_id"] = task_path.stem
                        upload["asr_task_path"] = str(task_path)
                        upload["asr_queued_at"] = now
                        created_tasks.append(str(task_path))
            else:
                if str(upload.get("status") or "") == "processed" and not request.force:
                    return {"status": "already_processed", "created_tasks": [], "existing_tasks": []}
                active_upload = common._find_active_stream_task(
                    session_id=session_id,
                    task_type="stream_upload_chunk",
                    match_fields={"upload_chunk_index": int(request.chunk_index)},
                )
                if active_upload is not None:
                    state_key, task_path, _payload = active_upload
                    upload["task_id"] = task_path.stem
                    upload["task_path"] = str(task_path)
                    upload["status"] = "queued" if state_key.endswith("_queued") else "processing" if state_key.endswith("_in_progress") else "processed"
                    existing_tasks.append(str(task_path))
                else:
                    upload["status"] = "queued"
                    upload["error"] = None
                    upload["forced_retry"] = bool(request.force)
                    upload["retry_queued_at"] = now
                    task_path = enqueue_stream_upload_task(
                        project_root=common.PROJECT_ROOT,
                        session_id=session_id,
                        stream_id=str(state.get("stream_id") or ""),
                        upload_chunk_id=str(upload.get("upload_chunk_id") or upload.get("chunk_id") or ""),
                        upload_chunk_index=int(request.chunk_index),
                        upload_chunk_path=str(upload.get("path") or ""),
                        checksum=str(upload.get("checksum") or ""),
                        force=True,
                    )
                    upload["task_id"] = task_path.stem
                    upload["task_path"] = str(task_path)
                    created_tasks.append(str(task_path))

            new_uploads = []
            for item in upload_chunks:
                if int(item.get("upload_chunk_index", item.get("chunk_index", -1))) == int(request.chunk_index):
                    new_uploads.append(upload)
                else:
                    new_uploads.append(item)
            state["upload_chunks"] = new_uploads
            state["received_chunks"] = new_uploads
            return {"status": "ok", "created_tasks": created_tasks, "existing_tasks": existing_tasks}

        updated_state, retry_result = manager.update_stream_state_locked(_retry_mutation)
        if retry_result.get("error_status"):
            return JSONResponse(
                status_code=int(retry_result.get("error_status") or 500),
                content={
                    "status": retry_result.get("status", "error"),
                    "session_id": session_id,
                    "chunk_index": request.chunk_index,
                    "message": retry_result.get("message"),
                    "frontend_should_reupload_chunk": bool(retry_result.get("frontend_should_reupload_chunk")),
                    "conflict_chunks": retry_result.get("conflict_chunks"),
                },
            )
        if retry_result.get("status") == "already_processed":
            return JSONResponse(
                status_code=200,
                content={"status": "already_processed", "session_id": session_id, "chunk_index": request.chunk_index, "task_created": False},
            )
        created_tasks = [str(path) for path in retry_result.get("created_tasks", []) or []]
        existing_tasks = [str(path) for path in retry_result.get("existing_tasks", []) or []]
        backpressure = compute_backpressure(project_root=common.PROJECT_ROOT, stream_latency=updated_state.get("latency"))
        response_status = "retry_queued" if created_tasks else "retry_already_queued" if existing_tasks else "nothing_to_retry"
        can_upload_next = str(updated_state.get("status") or "") == "running" and backpressure.get("recommended_action") != "pause_upload"
        return JSONResponse(
            status_code=200,
            content={
                "status": response_status,
                "session_id": session_id,
                "chunk_index": request.chunk_index,
                "forced_retry": bool(request.force),
                "task_created": bool(created_tasks),
                "task_paths": created_tasks,
                "existing_task_paths": existing_tasks,
                "backpressure": backpressure,
                "can_upload_next_chunk": can_upload_next,
            },
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.post("/runtime/clear_old_tasks")
async def clear_old_tasks_api(
    keep_session_id: str,
    x_em2mem_admin_token: Optional[str] = Header(default=None, alias="X-Em2Mem-Admin-Token"),
    authorization: Optional[str] = Header(default=None),
) -> JSONResponse:
    if not common._valid_session_id(keep_session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid keep_session_id"})
    if not common._admin_token_ok(x_em2mem_admin_token, authorization):
        return JSONResponse(
            status_code=403,
            content={
                "status": "error",
                "message": "runtime admin token required",
                "token_header": "X-Em2Mem-Admin-Token",
            },
        )
    try:
        from harnesses.em2mem_online.streaming.pipeline.active_session import clear_old_session_tasks, write_active_session

        write_active_session(common.PROJECT_ROOT, keep_session_id, reason="manual_clear_old_tasks")
        result = clear_old_session_tasks(common.PROJECT_ROOT, keep_session_id=keep_session_id, reason="manual_clear_old_tasks")
        return JSONResponse(
            status_code=200,
            content={
                "status": "ok",
                "keep_session_id": keep_session_id,
                **result,
            },
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


@router.post("/upload_video")
async def upload_video(
    file: Optional[UploadFile] = File(default=None),
) -> JSONResponse:
    if file is None:
        return JSONResponse(
            status_code=400,
            content={
                "status": "error",
                "message": "No file uploaded. Expected form field 'file'.",
            },
        )

    session_id = uuid4().hex[:12]
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    video_path = session_dir / "input.mp4"
    metadata_path = session_dir / "metadata.json"
    size_bytes = 0

    try:
        session_dir.mkdir(parents=True, exist_ok=False)

        with video_path.open("wb") as output_file:
            while True:
                chunk = await file.read(common.CHUNK_SIZE_BYTES)
                if not chunk:
                    break
                size_bytes += len(chunk)
                output_file.write(chunk)

        if size_bytes == 0:
            if video_path.exists():
                video_path.unlink()
            session_dir.rmdir()
            return JSONResponse(
                status_code=400,
                content={"status": "error", "message": "Uploaded file is empty."},
            )

        metadata = {
            "session_id": session_id,
            "original_filename": file.filename,
            "saved_video_path": str(video_path),
            "size_bytes": size_bytes,
            "upload_time": datetime.now(timezone.utc).isoformat(),
        }
        metadata_path.write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        write_status(
            session_dir=session_dir,
            session_id=session_id,
            status="uploaded",
            stage="uploaded",
            progress=0,
            error=None,
        )

        preprocess_queued = common._env_bool("EM2MEM_AUTO_PREPROCESS", True)
        task_path = None
        if preprocess_queued:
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
            status_code=200,
            content={
                "status": "uploaded",
                "session_id": session_id,
                "filename": file.filename,
                "video_path": str(video_path),
                "size_bytes": size_bytes,
                "preprocess_queued": preprocess_queued,
                "task_path": str(task_path) if task_path else None,
            },
        )
    except OSError as exc:
        if video_path.exists():
            video_path.unlink()
        if metadata_path.exists():
            metadata_path.unlink()
        if session_dir.exists():
            try:
                session_dir.rmdir()
            except OSError:
                pass
        return JSONResponse(
            status_code=500,
            content={
                "status": "error",
                "message": f"Failed to save uploaded file: {exc}",
            },
        )
    finally:
        await file.close()
