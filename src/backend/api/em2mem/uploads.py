from typing import Optional
from uuid import uuid4
from fastapi import File
from fastapi import Form
from fastapi import UploadFile
from fastapi.responses import JSONResponse
from harnesses.em2mem_online.preprocess.io_utils import read_json
from harnesses.em2mem_online.streaming.pipeline.stream_timeline import append_timeline_event
from services.em2mem import common
from services.em2mem import streaming
from fastapi import APIRouter


router = APIRouter()


@router.post("/stream/{session_id}/frame")
async def stream_upload_frame(
    session_id: str,
    frame: Optional[UploadFile] = File(default=None),
    frame_index: int = Form(...),
    client_ts_ms: Optional[int] = Form(default=None),
    relative_ts_ms: Optional[int] = Form(default=None),
    source_ts_ms: Optional[int] = Form(default=None),
    device_ts_ms: Optional[int] = Form(default=None),
    timestamp_source: Optional[str] = Form(default=None),
    width: Optional[int] = Form(default=None),
    height: Optional[int] = Form(default=None),
    format_hint: Optional[str] = Form(default=None, alias="format"),
    source: str = Form(default="camera_take_photo"),
) -> JSONResponse:
    if frame is None:
        return JSONResponse(status_code=400, content={"status": "error", "message": "No image uploaded. Expected form field 'frame'."})
    if not common._valid_session_id(session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
    if int(frame_index) < 0:
        return JSONResponse(status_code=400, content={"status": "error", "message": "frame_index must be >= 0"})
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    inactive = common._inactive_session_response(session_id)
    if inactive is not None:
        return inactive
    try:
        from harnesses.em2mem_online.streaming.pipeline.frame_stream import frame_stream_input_mode
        from harnesses.em2mem_online.streaming.pipeline.rokid_ingest import (
            ROKID_DEFAULT_VIDEO_SOURCE,
            RokidNormalizationError,
            is_rokid_input_mode,
            normalize_rokid_frame_upload,
        )
        from harnesses.em2mem_online.streaming.pipeline.realtime_ingest import ingest_frame

        stream_state = read_json(session_dir / "stream" / "stream_state.json", default={})
        if not isinstance(stream_state, dict):
            stream_state = {}
        input_mode = frame_stream_input_mode(stream_state.get("input_mode") or "frame_audio_stream")
        payload = await frame.read()
        effective_source = str(source or "").strip()
        effective_source_ts_ms = source_ts_ms if source_ts_ms is not None else device_ts_ms
        if is_rokid_input_mode(input_mode):
            if not effective_source or effective_source == "camera_take_photo":
                effective_source = ROKID_DEFAULT_VIDEO_SOURCE
            try:
                payload, format_hint, _ = normalize_rokid_frame_upload(
                    payload,
                    format_hint=format_hint,
                    filename=frame.filename,
                    width=width,
                    height=height,
                )
            except RokidNormalizationError as exc:
                return JSONResponse(status_code=400, content={"status": "error", "message": str(exc), "input_mode": input_mode})
        else:
            effective_source = effective_source or "camera_take_photo"
        result = ingest_frame(
            common.PROJECT_ROOT,
            session_id,
            payload,
            frame_index=int(frame_index),
            client_ts_ms=client_ts_ms,
            relative_ts_ms=relative_ts_ms,
            source_ts_ms=effective_source_ts_ms,
            timestamp_source=timestamp_source,
            width=width,
            height=height,
            format=format_hint,
            source=effective_source,
            input_mode=input_mode,
            filename_hint=frame.filename,
            async_memory_updates=is_rokid_input_mode(input_mode),
            allow_live_input=is_rokid_input_mode(input_mode),
        )
        status_code = int(result.pop("_http_status_code", 200))
        return JSONResponse(status_code=status_code, content=result)
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})
    finally:
        await frame.close()


@router.post("/rokid/{session_id}/frame")
async def rokid_upload_frame(
    session_id: str,
    frame: Optional[UploadFile] = File(default=None),
    frame_index: int = Form(...),
    client_ts_ms: Optional[int] = Form(default=None),
    relative_ts_ms: Optional[int] = Form(default=None),
    source_ts_ms: Optional[int] = Form(default=None),
    device_ts_ms: Optional[int] = Form(default=None),
    timestamp_source: Optional[str] = Form(default=None),
    width: Optional[int] = Form(default=None),
    height: Optional[int] = Form(default=None),
    format_hint: Optional[str] = Form(default=None, alias="format"),
    source: str = Form(default="rokid_sdk_video"),
) -> JSONResponse:
    guard = streaming._require_rokid_session(session_id)
    if guard is not None:
        if frame is not None:
            await frame.close()
        return guard
    return await stream_upload_frame(
        session_id=session_id,
        frame=frame,
        frame_index=frame_index,
        client_ts_ms=client_ts_ms,
        relative_ts_ms=relative_ts_ms,
        source_ts_ms=source_ts_ms,
        device_ts_ms=device_ts_ms,
        timestamp_source=timestamp_source,
        width=width,
        height=height,
        format_hint=format_hint,
        source=source,
    )


@router.post("/stream/{session_id}/audio_chunk")
async def stream_upload_audio_chunk(
    session_id: str,
    audio: Optional[UploadFile] = File(default=None),
    audio_index: int = Form(...),
    client_ts_ms: Optional[int] = Form(default=None),
    relative_ts_ms: Optional[int] = Form(default=None),
    source_ts_ms: Optional[int] = Form(default=None),
    device_ts_ms: Optional[int] = Form(default=None),
    timestamp_source: Optional[str] = Form(default=None),
    duration_ms: Optional[int] = Form(default=None),
    sample_rate: Optional[int] = Form(default=None),
    channels: Optional[int] = Form(default=None),
    sample_width: Optional[int] = Form(default=None),
    encoding: Optional[str] = Form(default=None),
    audio_format: Optional[str] = Form(default=None, alias="format"),
    source: str = Form(default="recorder_manager"),
) -> JSONResponse:
    if audio is None:
        return JSONResponse(status_code=400, content={"status": "error", "message": "No audio uploaded. Expected form field 'audio'."})
    if not common._valid_session_id(session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
    if int(audio_index) < 0:
        return JSONResponse(status_code=400, content={"status": "error", "message": "audio_index must be >= 0"})
    if not common._env_bool("EM2MEM_AUDIO_STREAM_ENABLED", True):
        return JSONResponse(
            status_code=409,
            content={
                "status": "audio_stream_disabled",
                "message": "audio stream is disabled by EM2MEM_AUDIO_STREAM_ENABLED=0",
                "session_id": session_id,
            },
        )
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    inactive = common._inactive_session_response(session_id)
    if inactive is not None:
        return inactive
    try:
        from harnesses.em2mem_online.streaming.pipeline.frame_stream import frame_stream_input_mode
        from harnesses.em2mem_online.streaming.pipeline.rokid_ingest import (
            ROKID_DEFAULT_AUDIO_SOURCE,
            RokidNormalizationError,
            is_rokid_input_mode,
            normalize_rokid_audio_upload,
        )
        from harnesses.em2mem_online.streaming.pipeline.realtime_ingest import ingest_audio_chunk

        stream_state = read_json(session_dir / "stream" / "stream_state.json", default={})
        if not isinstance(stream_state, dict):
            stream_state = {}
        input_mode = frame_stream_input_mode(stream_state.get("input_mode") or "frame_audio_stream")
        payload = await audio.read()
        effective_source = str(source or "").strip()
        effective_source_ts_ms = source_ts_ms if source_ts_ms is not None else device_ts_ms
        if is_rokid_input_mode(input_mode):
            if not effective_source or effective_source == "recorder_manager":
                effective_source = ROKID_DEFAULT_AUDIO_SOURCE
            try:
                payload, audio_format, _ = normalize_rokid_audio_upload(
                    payload,
                    format_hint=audio_format,
                    filename=audio.filename,
                    sample_rate=sample_rate,
                    channels=channels,
                    sample_width=sample_width,
                    encoding=encoding,
                )
            except RokidNormalizationError as exc:
                return JSONResponse(status_code=400, content={"status": "error", "message": str(exc), "input_mode": input_mode})
        else:
            effective_source = effective_source or "recorder_manager"
        result = ingest_audio_chunk(
            common.PROJECT_ROOT,
            session_id,
            payload,
            audio_index=int(audio_index),
            client_ts_ms=client_ts_ms,
            relative_ts_ms=relative_ts_ms,
            source_ts_ms=effective_source_ts_ms,
            timestamp_source=timestamp_source,
            duration_ms=duration_ms,
            sample_rate=sample_rate,
            channels=channels,
            format=audio_format,
            content_type=audio.content_type,
            source=effective_source,
            input_mode=input_mode,
            filename_hint=audio.filename,
            enqueue_asr=True,
            allow_live_input=is_rokid_input_mode(input_mode),
        )
        status_code = int(result.pop("_http_status_code", 200))
        return JSONResponse(status_code=status_code, content=result)
    except Exception as exc:
        common._append_timeline_event_safe(
            session_dir,
            "audio_chunk_error",
            chunk_index=int(audio_index),
            chunk_id=f"audio_{int(audio_index):06d}",
            metadata={"error": str(exc)},
        )
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc), "session_id": session_id, "audio_index": int(audio_index)})
    finally:
        await audio.close()


@router.post("/rokid/{session_id}/audio_chunk")
async def rokid_upload_audio_chunk(
    session_id: str,
    audio: Optional[UploadFile] = File(default=None),
    audio_index: int = Form(...),
    client_ts_ms: Optional[int] = Form(default=None),
    relative_ts_ms: Optional[int] = Form(default=None),
    source_ts_ms: Optional[int] = Form(default=None),
    device_ts_ms: Optional[int] = Form(default=None),
    timestamp_source: Optional[str] = Form(default=None),
    duration_ms: Optional[int] = Form(default=None),
    sample_rate: Optional[int] = Form(default=None),
    channels: Optional[int] = Form(default=None),
    sample_width: Optional[int] = Form(default=None),
    encoding: Optional[str] = Form(default=None),
    audio_format: Optional[str] = Form(default=None, alias="format"),
    source: str = Form(default="rokid_sdk_audio"),
) -> JSONResponse:
    guard = streaming._require_rokid_session(session_id)
    if guard is not None:
        if audio is not None:
            await audio.close()
        return guard
    return await stream_upload_audio_chunk(
        session_id=session_id,
        audio=audio,
        audio_index=audio_index,
        client_ts_ms=client_ts_ms,
        relative_ts_ms=relative_ts_ms,
        source_ts_ms=source_ts_ms,
        device_ts_ms=device_ts_ms,
        timestamp_source=timestamp_source,
        duration_ms=duration_ms,
        sample_rate=sample_rate,
        channels=channels,
        sample_width=sample_width,
        encoding=encoding,
        audio_format=audio_format,
        source=source,
    )


@router.post("/stream/{session_id}/chunk")
async def stream_upload_chunk(
    session_id: str,
    file: Optional[UploadFile] = File(default=None),
    chunk_index: int = Form(...),
    chunk_start_time: Optional[float] = Form(default=None),
    chunk_duration: Optional[float] = Form(default=None),
    is_last: bool = Form(default=False),
    client_timestamp: Optional[str] = Form(default=None),
) -> JSONResponse:
    if file is None:
        return JSONResponse(status_code=400, content={"status": "error", "message": "No file uploaded. Expected form field 'file'."})
    if not common._valid_session_id(session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    inactive = common._inactive_session_response(session_id)
    if inactive is not None:
        return inactive
    try:
        from harnesses.em2mem_online.memory.short_term.stream_chunk_manager import StreamChunkManager, probe_duration
        from harnesses.em2mem_online.streaming.pipeline.stream_timeline import append_timeline_event

        manager = StreamChunkManager(session_dir)
        state = manager.load_stream_state(default={})
        if not state:
            return JSONResponse(status_code=409, content={"status": "error", "message": "stream not started"})
        if str(state.get("status") or "") in {"ending", "ended"}:
            return JSONResponse(
                status_code=409,
                content={
                    "status": "stream_not_accepting_chunks",
                    "message": "stream is ending or ended; use retry_chunk for failed chunks",
                    "session_id": session_id,
                    "stream_status": state.get("status"),
                },
            )
        stream_id = str(state.get("stream_id") or "")
        processing_seconds = float(state.get("processing_chunk_seconds") or state.get("chunk_duration") or 5.0)
        upload_chunk_id = manager.make_upload_chunk_id(int(chunk_index))
        tmp_path = manager.tmp_dir / f"{upload_chunk_id}_{uuid4().hex[:8]}.tmp"
        manager.tmp_dir.mkdir(parents=True, exist_ok=True)
        manager.upload_chunks_dir.mkdir(parents=True, exist_ok=True)
        manager.chunks_dir.mkdir(parents=True, exist_ok=True)
        size_bytes = 0
        with tmp_path.open("wb") as output:
            while True:
                data = await file.read(common.CHUNK_SIZE_BYTES)
                if not data:
                    break
                size_bytes += len(data)
                output.write(data)
        if size_bytes <= 0:
            tmp_path.unlink(missing_ok=True)
            return JSONResponse(status_code=400, content={"status": "error", "message": "Uploaded chunk is empty."})
        checksum = common._sha256_path(tmp_path)
        try:
            actual_duration = probe_duration(tmp_path)
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            print(
                f"[stream_upload] duration probe failed session_id={session_id} chunk_index={chunk_index}: {exc}",
                flush=True,
            )
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "session_id": session_id,
                    "chunk_index": int(chunk_index),
                    "message": f"failed to probe uploaded chunk duration: {exc}",
                    "frontend_should_reupload_chunk": True,
                },
            )
        try:
            registered = manager.register_upload_chunk_transaction(
                tmp_upload_path=tmp_path,
                upload_chunk_index=int(chunk_index),
                checksum=checksum,
                size_bytes=size_bytes,
                actual_duration=actual_duration,
                client_timestamp=client_timestamp,
                is_last=bool(is_last),
            )
        except ValueError as exc:
            tmp_path.unlink(missing_ok=True)
            from harnesses.em2mem_online.streaming.pipeline.backpressure import compute_backpressure

            backpressure = compute_backpressure(project_root=common.PROJECT_ROOT, stream_latency=manager.load_stream_state(default={}).get("latency"))
            return JSONResponse(
                status_code=409,
                content={
                    "status": "conflict",
                    "message": str(exc),
                    "session_id": session_id,
                    "chunk_index": int(chunk_index),
                    "can_upload_next_chunk": backpressure.get("recommended_action") != "pause_upload",
                    "backpressure": backpressure,
                },
            )
        except Exception as exc:
            tmp_path.unlink(missing_ok=True)
            print(f"[stream_upload] state registration failed session_id={session_id} chunk_index={chunk_index}: {exc}", flush=True)
            return JSONResponse(
                status_code=500,
                content={"status": "error", "message": f"failed to register uploaded chunk: {exc}"},
            )
        task_path = None
        task_created = False
        if not registered.get("duplicate"):
            task_path = manager.enqueue_ready_upload_chunk(common.PROJECT_ROOT)
            task_created = task_path is not None
        updated_state = manager.load_stream_state(default={})
        upload_chunk = registered.get("upload_chunk") if isinstance(registered.get("upload_chunk"), dict) else {}
        rel_path = str(upload_chunk.get("path") or f"stream/upload_chunks/{upload_chunk_id}.mp4")
        from harnesses.em2mem_online.streaming.pipeline.backpressure import compute_backpressure

        backpressure = compute_backpressure(project_root=common.PROJECT_ROOT, stream_latency=updated_state.get("latency"))
        response_status = "duplicate_ignored" if registered.get("duplicate") else str(registered.get("status") or "chunk_received")
        if response_status == "received":
            response_status = "chunk_received"
        can_upload_next = str(updated_state.get("status") or "") == "running" and backpressure.get("recommended_action") != "pause_upload"
        video_path = session_dir / "input.mp4"
        append_timeline_event(
            session_dir,
            "chunk_received",
            chunk_index=int(chunk_index),
            chunk_id=upload_chunk_id,
            metadata={
                "status": response_status,
                "size_bytes": size_bytes,
                "task_created": task_created,
                "actual_duration": upload_chunk.get("actual_duration"),
            },
        )
        if task_created:
            append_timeline_event(
                session_dir,
                "stream_chunk_queued",
                chunk_index=int(chunk_index),
                chunk_id=upload_chunk_id,
                metadata={"task_id": task_path.stem if task_path else upload_chunk.get("task_id"), "upload_level": True},
            )
        return JSONResponse(
            status_code=200,
            content={
                "status": response_status,
                "session_id": session_id,
                "stream_id": stream_id,
                "chunk_id": upload_chunk_id,
                "upload_chunk_id": upload_chunk_id,
                "chunk_index": int(chunk_index),
                "upload_chunk_index": int(chunk_index),
                "size_bytes": size_bytes,
                "received_bytes": size_bytes,
                "chunk_path": rel_path,
                "upload_chunk_path": rel_path,
                "actual_duration": upload_chunk.get("actual_duration"),
                "upload_duration": upload_chunk.get("upload_duration"),
                "processing_chunk_seconds": round(float(processing_seconds), 3),
                "processing_chunk_count": len(upload_chunk.get("processing_chunks") or []),
                "processing_chunks": upload_chunk.get("processing_chunks") or [],
                "video_path": str(video_path),
                "message": "duplicate chunk ignored" if registered.get("duplicate") else "chunk saved",
                "task_created": task_created,
                "task_id": upload_chunk.get("task_id") or (task_path.stem if task_path else None),
                "stream_chunk_task_id": upload_chunk.get("task_id") or (task_path.stem if task_path else None),
                "stream_asr_task_id": upload_chunk.get("asr_task_id"),
                "asr_queued": bool(upload_chunk.get("asr_task_id")),
                "task_path": upload_chunk.get("task_path") or (str(task_path) if task_path else None),
                "duplicate": bool(registered.get("duplicate")),
                "next_expected_chunk_index": updated_state.get("next_expected_chunk_index", 0),
                "next_expected_upload_chunk_index": updated_state.get("next_expected_upload_chunk_index", 0),
                "next_expected_proc_index": updated_state.get("next_expected_proc_index", 0),
                "can_upload_next_chunk": can_upload_next,
                "backpressure": backpressure,
            },
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})
    finally:
        await file.close()
