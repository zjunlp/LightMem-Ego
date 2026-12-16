import asyncio
import json
import os
import time
import threading
from pathlib import Path
from typing import Any
from typing import Optional
from uuid import uuid4
from fastapi import UploadFile
from fastapi import Request as FastAPIRequest
from fastapi.responses import JSONResponse
from fastapi.responses import StreamingResponse
from harnesses.em2mem_online.preprocess.io_utils import read_json
from harnesses.em2mem_online.preprocess.io_utils import utc_now_iso
from harnesses.em2mem_online.preprocess.io_utils import write_json_atomic
from harnesses.em2mem_online.preprocess.text_normalization import normalize_user_visible_text_fields
from harnesses.em2mem_online.preprocess.text_normalization import simplify_chinese_text
from harnesses.em2mem_online.preprocess.task_queue import enqueue_query_task
from harnesses.em2mem_online.preprocess.task_queue import enqueue_query_warmup_task
from harnesses.em2mem_online.preprocess.task_queue import ensure_queue_dirs
from harnesses.em2mem_online.retrieval.retrieval_scheme import normalize_long_term_retrieval_scheme
from harnesses.em2mem_online.query.stream_transport import query_stream_events_path
from harnesses.em2mem_online.query.stream_transport import read_query_stream_events
from harnesses.em2mem_online.preprocess.task_queue import enqueue_stream_asr_task, get_queue_dirs
from services.em2mem import common
from services.em2mem import schemas


def _start_query_warmup_thread(session_id: str, *, reason: str = "stream_start", wait_for_memory: bool = False) -> None:
    if not common._env_bool("EM2MEM_QUERY_WARMUP_ON_STREAM_START", True):
        return
    if common._env_bool("EM2MEM_QUERY_WARMUP_VIA_WORKER", True):
        try:
            task_path = enqueue_query_warmup_task(
                common.PROJECT_ROOT,
                session_id,
                reason=reason,
                wait_for_memory=wait_for_memory,
                long_term_retrieval_scheme=normalize_long_term_retrieval_scheme(None),
            )
            print(f"[api] query warmup queued session={session_id} task={task_path.name} reason={reason}", flush=True)
            return
        except Exception as exc:
            print(f"[api] query warmup enqueue failed session={session_id}: {exc}", flush=True)

    def _run() -> None:
        try:
            from harnesses.em2mem_online.query.warmup import warm_query_session

            long_term_retrieval_scheme = normalize_long_term_retrieval_scheme(None)
            result = warm_query_session(
                session_id=session_id,
                sessions_root=common.ONLINE_SESSIONS_DIR,
                wait_for_memory=wait_for_memory,
                reason=reason,
                long_term_retrieval_scheme=long_term_retrieval_scheme,
            )
            print(
                f"[api] query warmup session={session_id} status={result.get('status')} "
                f"long_term_retrieval_scheme={long_term_retrieval_scheme} total_ms={result.get('total_ms')}",
                flush=True,
            )
        except Exception as exc:
            print(f"[api] query warmup session={session_id} failed: {exc}", flush=True)

    threading.Thread(target=_run, name=f"query-warmup-{session_id}", daemon=True).start()


def _json_response_content(response: JSONResponse) -> dict[str, Any]:
    try:
        payload = json.loads(response.body.decode("utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _attach_answer_audio_for_response(
    result: dict[str, Any],
    session_id: str,
    request: Any,
    *,
    task_id: str | None = None,
) -> dict[str, Any]:
    if not bool(getattr(request, "answer_tts", False)):
        return result
    try:
        from harnesses.em2mem_online.preprocess.tts_xfyun import attach_answer_audio_to_result

        return attach_answer_audio_to_result(
            result=result,
            sessions_root=common.ONLINE_SESSIONS_DIR,
            session_id=session_id,
            client_source=str(getattr(request, "client_source", "") or ""),
            input_method=str(getattr(request, "input_method", "") or ""),
            task_id=task_id,
        )
    except Exception as exc:
        result.setdefault(
            "answer_tts",
            {
                "status": "failed",
                "backend": "xfyun_tts",
                "error": str(exc),
                "created_at": utc_now_iso(),
            },
        )
        return result


def _sse_event(event: str, data: Any) -> str:
    if isinstance(data, dict):
        data = dict(data)
        data.setdefault("server_sent_at", utc_now_iso())
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False, default=str)}\n\n"


def _stream_error_response(
    session_id: str,
    question: str,
    message: str,
    *,
    result: dict[str, Any] | None = None,
    status_code: int = 200,
) -> StreamingResponse:
    result_payload = {
        "status": "error",
        "response_mode": "stream",
        "session_id": session_id,
        "question": question,
        "message": message,
        "answer": "",
    }
    if result:
        result_payload.update(result)
        result_payload.setdefault("response_mode", "stream")
        result_payload.setdefault("session_id", session_id)
        result_payload.setdefault("question", question)
        result_payload.setdefault("answer", "")
        result_payload.setdefault("message", message)

    async def _events():
        yield _sse_event(
            "start",
            {
                "type": "start",
                "session_id": session_id,
                "question": question,
                "response_mode": "stream",
            },
        )
        yield _sse_event(
            "error",
            {
                "type": "error",
                "status": "error",
                "message": message,
                "session_id": session_id,
            },
        )
        yield _sse_event(
            "done",
            {
                "type": "done",
                "status": "error",
                "message": message,
                "result": normalize_user_visible_text_fields(result_payload),
            },
        )

    return StreamingResponse(
        _events(),
        status_code=status_code,
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _new_stream_query_task(
    session_id: str,
    request: Any,
    long_term_retrieval_scheme: str,
    *,
    allow_inactive_session: bool = False,
    task_source: str = "api_stream",
) -> dict[str, Any]:
    task_id = f"{session_id}_{uuid4().hex[:8]}"
    now = utc_now_iso()
    return {
        "task_id": task_id,
        "task_type": "query",
        "task_source": task_source,
        "session_id": session_id,
        "question": request.question,
        "top_k": request.top_k,
        "retrieval_mode": request.retrieval_mode,
        "use_image_evidence": request.use_image_evidence,
        "max_image_frames": request.max_image_frames,
        "max_image_evidence": request.max_image_evidence if request.max_image_evidence is not None else 9,
        "text_top_k": request.text_top_k,
        "visual_top_k": request.visual_top_k,
        "final_evidence_k": request.final_evidence_k,
        "memory_mode": request.memory_mode,
        "use_interaction_cache": request.use_interaction_cache,
        "cache_mode": request.cache_mode,
        "use_current": request.use_current,
        "use_short_term": request.use_short_term,
        "use_long_term": request.use_long_term,
        "debug_router": request.debug_router,
        "long_term_retrieval_scheme": long_term_retrieval_scheme,
        "retrieval_scheme": long_term_retrieval_scheme,
        "client_source": request.client_source,
        "input_method": request.input_method,
        "allow_inactive_session": bool(allow_inactive_session),
        "response_mode": "stream",
        "priority": 0,
        "query_priority_reason": "stream",
        "status": "in_progress",
        "created_at": now,
        "claimed_at": now,
        "updated_at": now,
    }


def _new_direct_query_task(
    session_id: str,
    request: Any,
    long_term_retrieval_scheme: str,
    *,
    allow_inactive_session: bool = False,
    task_source: str = "api_sync",
    response_mode: str = "legacy",
) -> dict[str, Any]:
    task = _new_stream_query_task(
        session_id,
        request,
        long_term_retrieval_scheme,
        allow_inactive_session=allow_inactive_session,
        task_source=task_source,
    )
    task["response_mode"] = response_mode
    task["query_priority_reason"] = response_mode
    return task


def _finish_stream_query_task(
    task: dict[str, Any],
    status: str,
    *,
    result: dict[str, Any] | None = None,
    error: str | None = None,
) -> Path | None:
    if status not in {"done", "failed"}:
        raise ValueError(f"Unsupported stream query task status: {status}")
    try:
        dirs = ensure_queue_dirs(common.PROJECT_ROOT)
        output_dir = dirs["query_done"] if status == "done" else dirs["query_failed"]
        task = dict(task)
        task["status"] = status
        task["error"] = error
        if result is not None:
            task["result"] = result
        task["updated_at"] = utc_now_iso()
        output_path = output_dir / f"{task['task_id']}.json"
        write_json_atomic(output_path, task)
        return output_path
    except Exception as exc:
        print(f"[stream_query_task] finish failed task_id={task.get('task_id')}: {exc}", flush=True)
        return None


def _finish_stream_query_task_failure(
    task: dict[str, Any],
    message: str,
    *,
    result: dict[str, Any] | None = None,
) -> Path | None:
    response_mode = str(task.get("response_mode") or "stream")
    error_result = {
        "status": "failed",
        "response_mode": response_mode,
        "session_id": task.get("session_id"),
        "question": task.get("question"),
        "message": message,
        "answer": "",
    }
    if result:
        error_result.update(result)
        error_result.setdefault("response_mode", response_mode)
        error_result.setdefault("session_id", task.get("session_id"))
        error_result.setdefault("question", task.get("question"))
        error_result.setdefault("message", message)
        error_result.setdefault("answer", "")
    return _finish_stream_query_task(task, "failed", result=error_result, error=message)


def _record_failed_stream_query_task(
    session_id: str,
    request: Any,
    message: str,
    *,
    result: dict[str, Any] | None = None,
    allow_inactive_session: bool = False,
    task_source: str = "api_stream",
) -> str:
    long_term_retrieval_scheme = normalize_long_term_retrieval_scheme(
        request.long_term_retrieval_scheme or request.retrieval_scheme
    )
    stream_task = _new_stream_query_task(
        session_id,
        request,
        long_term_retrieval_scheme,
        allow_inactive_session=allow_inactive_session,
        task_source=task_source,
    )
    _finish_stream_query_task_failure(stream_task, message, result=result)
    return str(stream_task["task_id"])


async def _ask_streaming_response(
    session_id: str,
    request: "AskRequest",
    *,
    api_base_url: str = "",
    allow_inactive_session: bool = False,
    task_source: str = "api_stream",
) -> StreamingResponse:
    long_term_retrieval_scheme = normalize_long_term_retrieval_scheme(
        request.long_term_retrieval_scheme or request.retrieval_scheme
    )
    try:
        task_path = enqueue_query_task(
            project_root=common.PROJECT_ROOT,
            session_id=session_id,
            question=request.question,
            top_k=request.top_k,
            retrieval_mode=request.retrieval_mode,
            use_image_evidence=request.use_image_evidence,
            max_image_frames=request.max_image_frames,
            max_image_evidence=request.max_image_evidence,
            text_top_k=request.text_top_k,
            visual_top_k=request.visual_top_k,
            final_evidence_k=request.final_evidence_k,
            memory_mode=request.memory_mode,
            use_interaction_cache=request.use_interaction_cache,
            cache_mode=request.cache_mode,
            use_current=request.use_current,
            use_short_term=request.use_short_term,
            use_long_term=request.use_long_term,
            debug_router=request.debug_router,
            long_term_retrieval_scheme=long_term_retrieval_scheme,
            retrieval_scheme=request.retrieval_scheme,
            client_source=request.client_source,
            input_method=request.input_method,
            answer_tts=request.answer_tts,
            allow_inactive_session=allow_inactive_session,
            task_source=task_source,
            response_mode="stream",
        )
    except Exception as exc:
        return _stream_error_response(session_id, request.question, f"failed to enqueue streaming query: {exc}")

    task_id = task_path.stem
    stream_events_path = query_stream_events_path(common.PROJECT_ROOT, task_id)
    dirs = ensure_queue_dirs(common.PROJECT_ROOT)
    poll_seconds = max(0.02, float(os.getenv("EM2MEM_QUERY_STREAM_POLL_SECONDS", "0.05") or 0.05))
    ping_seconds = max(1.0, float(os.getenv("EM2MEM_QUERY_STREAM_PING_SECONDS", "15") or 15))
    timeout_seconds = max(1.0, float(os.getenv("EM2MEM_QUERY_STREAM_TIMEOUT_SECONDS", "600") or 600))

    async def _events():
        started_at = asyncio.get_running_loop().time()
        last_emit_at = started_at
        offset = 0
        pending = b""
        error_emitted = False
        terminal_seen = False
        try:
            yield _sse_event(
                "start",
                {
                    "type": "start",
                    "task_id": task_id,
                    "session_id": session_id,
                    "question": request.question,
                    "response_mode": "stream",
                    "query_process": "query_worker",
                    "long_term_retrieval_scheme": long_term_retrieval_scheme,
                },
            )
            while True:
                events, offset, pending = read_query_stream_events(
                    stream_events_path,
                    offset=offset,
                    pending=pending,
                )
                for data in events:
                    event = str(data.get("type") or "message")
                    error_emitted = error_emitted or event == "error"
                    yield _sse_event(event, data)
                    last_emit_at = asyncio.get_running_loop().time()

                done_path = dirs["query_done"] / f"{task_id}.json"
                failed_path = dirs["query_failed"] / f"{task_id}.json"
                terminal_path = done_path if done_path.exists() else failed_path if failed_path.exists() else None
                if terminal_path is not None:
                    terminal_seen = True
                    payload = read_json(terminal_path, default={})
                    if not isinstance(payload, dict):
                        payload = {}
                    result = payload.get("result") if isinstance(payload.get("result"), dict) else {}
                    error = str(payload.get("error") or result.get("message") or "").strip()
                    status = "ok" if terminal_path == done_path else "error"
                    if status == "error" and not error_emitted:
                        yield _sse_event(
                            "error",
                            {"type": "error", "status": "error", "message": error or "query failed", "session_id": session_id},
                        )
                    enhanced_result = common._augment_evidence_frames_for_response(
                        {"result": result},
                        session_id,
                        api_base_url=api_base_url,
                    ).get("result", {})
                    done_payload = {
                        "type": "done",
                        "status": status,
                        "result": normalize_user_visible_text_fields(enhanced_result),
                    }
                    if error:
                        done_payload["message"] = error
                    yield _sse_event("done", done_payload)
                    break

                now = asyncio.get_running_loop().time()
                if now - started_at >= timeout_seconds:
                    message = f"streaming query timed out after {timeout_seconds:.1f}s"
                    yield _sse_event("error", {"type": "error", "status": "error", "message": message, "session_id": session_id})
                    yield _sse_event(
                        "done",
                        {
                            "type": "done",
                            "status": "error",
                            "message": message,
                            "result": {
                                "status": "error",
                                "response_mode": "stream",
                                "session_id": session_id,
                                "question": request.question,
                                "message": message,
                                "answer": "",
                            },
                        },
                    )
                    break
                if now - last_emit_at >= ping_seconds:
                    yield _sse_event(
                        "ping",
                        {
                            "type": "ping",
                            "session_id": session_id,
                            "task_id": task_id,
                            "ts": utc_now_iso(),
                        },
                    )
                    last_emit_at = now
                await asyncio.sleep(poll_seconds)
        finally:
            if terminal_seen and not common._env_bool("EM2MEM_QUERY_STREAM_KEEP_EVENTS", False):
                try:
                    stream_events_path.unlink()
                except FileNotFoundError:
                    pass

    return StreamingResponse(
        _events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


async def _prepare_audio_question_transcript(
    session_id: str,
    audio: Optional[UploadFile],
    *,
    duration_ms: Optional[int],
    sample_rate: Optional[int],
    channels: Optional[int],
    sample_width: Optional[int],
    encoding: Optional[str],
    audio_format: Optional[str],
    timing_id: str | None = None,
    timing_start: float | None = None,
) -> tuple[dict[str, Any] | None, JSONResponse | None]:
    prepare_started_at = time.perf_counter()
    common._vq_timing_log(
        "prepare_start",
        request_id=timing_id,
        session_id=session_id,
        elapsed_from_request_ms=common._vq_timing_ms(timing_start),
    )
    if audio is None:
        return None, JSONResponse(status_code=400, content={"status": "error", "message": "No audio uploaded. Expected form field 'audio'."})
    if not common._valid_session_id(session_id):
        return None, JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})

    inactive = common._inactive_session_response(session_id)
    if inactive is not None:
        return None, inactive

    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return None, JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})

    imports_started_at = time.perf_counter()
    from harnesses.em2mem_online.streaming.pipeline.frame_stream import frame_stream_input_mode
    from harnesses.em2mem_online.streaming.pipeline.rokid_ingest import RokidNormalizationError, normalize_rokid_audio_upload
    common._vq_timing_log(
        "prepare_imports_done",
        request_id=timing_id,
        session_id=session_id,
        stage_ms=common._vq_timing_ms(imports_started_at),
        elapsed_from_request_ms=common._vq_timing_ms(timing_start),
    )

    read_started_at = time.perf_counter()
    payload = await audio.read()
    common._vq_timing_log(
        "audio_read_done",
        request_id=timing_id,
        session_id=session_id,
        stage_ms=common._vq_timing_ms(read_started_at),
        elapsed_from_request_ms=common._vq_timing_ms(timing_start),
        upload_bytes=len(payload),
        filename=audio.filename or "",
        content_type=audio.content_type or "",
    )
    if not payload:
        return None, JSONResponse(status_code=400, content={"status": "error", "message": "empty audio question"})
    if len(payload) > common.CHUNK_SIZE_BYTES:
        return None, JSONResponse(status_code=413, content={"status": "error", "message": "audio question is too large"})

    state_started_at = time.perf_counter()
    stream_state = read_json(session_dir / "stream" / "stream_state.json", default={})
    if not isinstance(stream_state, dict):
        stream_state = {}
    input_mode = frame_stream_input_mode(stream_state.get("input_mode") or "frame_audio_stream")
    common._vq_timing_log(
        "stream_state_read_done",
        request_id=timing_id,
        session_id=session_id,
        stage_ms=common._vq_timing_ms(state_started_at),
        elapsed_from_request_ms=common._vq_timing_ms(timing_start),
        input_mode=input_mode,
    )
    normalize_started_at = time.perf_counter()
    original_payload_bytes = len(payload)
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
        common._vq_timing_log(
            "audio_normalize_done",
            request_id=timing_id,
            session_id=session_id,
            stage_ms=common._vq_timing_ms(normalize_started_at),
            elapsed_from_request_ms=common._vq_timing_ms(timing_start),
            input_bytes=original_payload_bytes,
            output_bytes=len(payload),
            audio_format=audio_format or "",
        )
    except RokidNormalizationError as exc:
        common._vq_timing_log(
            "audio_normalize_failed",
            request_id=timing_id,
            session_id=session_id,
            stage_ms=common._vq_timing_ms(normalize_started_at),
            elapsed_from_request_ms=common._vq_timing_ms(timing_start),
            error=str(exc),
        )
        return None, JSONResponse(status_code=400, content={"status": "error", "message": str(exc), "input_mode": input_mode})

    question_id = uuid4().hex
    question_dir = session_dir / "stream" / "audio_questions"
    path_started_at = time.perf_counter()
    question_dir.mkdir(parents=True, exist_ok=True)
    audio_path = question_dir / f"{question_id}.wav"
    transcript_json = question_dir / f"{question_id}.json"
    transcript_srt = question_dir / f"{question_id}.srt"
    common._vq_timing_log(
        "question_paths_ready",
        request_id=timing_id,
        session_id=session_id,
        audio_question_id=question_id,
        stage_ms=common._vq_timing_ms(path_started_at),
        elapsed_from_request_ms=common._vq_timing_ms(timing_start),
    )
    write_started_at = time.perf_counter()
    audio_path.write_bytes(payload)
    common._vq_timing_log(
        "audio_file_written",
        request_id=timing_id,
        session_id=session_id,
        audio_question_id=question_id,
        stage_ms=common._vq_timing_ms(write_started_at),
        elapsed_from_request_ms=common._vq_timing_ms(timing_start),
        bytes=len(payload),
        audio_path=str(audio_path.relative_to(session_dir)),
    )

    stream_id = str(stream_state.get("stream_id") or stream_state.get("session_id") or session_id)
    try:
        asr_started_at = time.perf_counter()
        segments = await _run_voice_question_asr_via_worker(
            session_id=session_id,
            stream_id=stream_id,
            question_id=question_id,
            audio_path=audio_path,
            output_srt=transcript_srt,
            output_json=transcript_json,
            duration_ms=duration_ms,
            timing_id=timing_id,
            timing_start=timing_start,
        )
        common._vq_timing_log(
            "asr_wait_returned",
            request_id=timing_id,
            session_id=session_id,
            audio_question_id=question_id,
            stage_ms=common._vq_timing_ms(asr_started_at),
            elapsed_from_request_ms=common._vq_timing_ms(timing_start),
            segment_count=len(segments),
        )
    except Exception as exc:
        print(f"[api] voice question worker ASR failed session={session_id} question_id={question_id}: {exc}", flush=True)
        return None, JSONResponse(
            status_code=502,
            content={
                "status": "error",
                "message": f"voice question ASR failed: {exc}",
                "session_id": session_id,
                "audio_question_id": question_id,
            },
        )
    question = simplify_chinese_text(" ".join(str(item.get("text") or "").strip() for item in segments if str(item.get("text") or "").strip()).strip())
    common._vq_timing_log(
        "transcript_ready",
        request_id=timing_id,
        session_id=session_id,
        audio_question_id=question_id,
        prepare_total_ms=common._vq_timing_ms(prepare_started_at),
        elapsed_from_request_ms=common._vq_timing_ms(timing_start),
        question_chars=len(question),
    )
    if not question:
        return None, JSONResponse(status_code=422, content={"status": "no_speech", "message": "no speech recognized", "session_id": session_id})

    return {
        "status": "ok",
        "session_id": session_id,
        "question": question,
        "audio_question_id": question_id,
        "audio_question_duration_ms": duration_ms,
        "input_mode": input_mode,
        "audio_format": audio_format,
    }, None


def _json_response_payload(response: JSONResponse) -> dict[str, Any]:
    try:
        payload = json.loads(response.body.decode("utf-8")) if response.body else {}
        return payload if isinstance(payload, dict) else {"status": "error", "message": str(payload)}
    except Exception:
        return {"status": "error", "message": "request failed"}


async def _handle_ask_session(
    session_id: str,
    request: schemas.AskRequest,
    *,
    http_request: FastAPIRequest = None,
    allow_inactive_session: bool = False,
    task_source: str = "api",
) -> JSONResponse | StreamingResponse:
    import_state_path = common.ONLINE_SESSIONS_DIR / session_id / "memory_import.json" if common._valid_memory_session_id(session_id) else None
    if import_state_path is not None and import_state_path.exists():
        imported = read_json(import_state_path, default={})
        if imported.get("state") != "ready" or imported.get("query_ready") is not True:
            return JSONResponse(status_code=409, content={"status": "not_ready", "session_id": session_id,
                "error": {"code": "memory_import_query_not_ready", "message": "Imported memories are still being prepared."}})
    upload_state_path = common.ONLINE_SESSIONS_DIR / session_id / "video_upload.json" if common._valid_session_id(session_id) else None
    if upload_state_path is not None and upload_state_path.exists():
        upload_state = read_json(upload_state_path, default={})
        if upload_state.get("status") != "ready" or upload_state.get("query_ready") is not True:
            return JSONResponse(status_code=409, content={
                "status":"not_ready", "session_id":session_id,
                "message":"Uploaded video memories and retrieval indexes are still being prepared.",
            })
    inactive = None if allow_inactive_session else common._inactive_session_response(session_id)
    if inactive is not None:
        response_mode = str(getattr(request, "response_mode", "legacy") or "legacy").strip().lower()
        stream_task_id = None
        if response_mode in {"stream", "streaming", "progressive"}:
            stream_task_id = _record_failed_stream_query_task(session_id, request, "inactive_session")
        common._append_qa_history_safe(
            session_id,
            question=request.question,
            client_source=request.client_source,
            input_method=request.input_method,
            status="failed",
            error="inactive_session",
            task_id=stream_task_id,
            response_mode=response_mode,
        )
        if response_mode in {"stream", "streaming", "progressive"}:
            return _stream_error_response(session_id, request.question, "inactive_session")
        return inactive
    try:
        from harnesses.em2mem_online.streaming.pipeline.rokid_day import resolve_query_session_context

        query_context = resolve_query_session_context(session_id, common.ONLINE_SESSIONS_DIR)
    except Exception:
        query_context = {
            "realtime_session_id": session_id,
            "short_term_session_id": session_id,
            "long_term_session_id": session_id,
            "interaction_cache_session_id": session_id,
        }
    realtime_session_id = str(query_context.get("realtime_session_id") or session_id)
    short_term_session_id = str(query_context.get("short_term_session_id") or realtime_session_id)
    long_term_session_id = str(query_context.get("long_term_session_id") or session_id)
    session_dir = common.ONLINE_SESSIONS_DIR / realtime_session_id
    short_term_session_dir = common.ONLINE_SESSIONS_DIR / short_term_session_id
    long_term_session_dir = common.ONLINE_SESSIONS_DIR / long_term_session_id
    memory_config = long_term_session_dir / "em2mem" / "memory_config.json"
    short_term_ready = False
    current_ready = False
    current_text_ready = False
    partial_transcript_ready = False
    frame_open_event_ready = False
    memory_status_question = False
    if session_dir.exists():
        try:
            from harnesses.em2mem_online.memory.short_term.mst_store import MSTStore

            short_term_ready = MSTStore(short_term_session_dir).is_ready()
        except Exception:
            short_term_ready = False
        try:
            from harnesses.em2mem_online.memory.current.mcur_store import MCurStore

            current_store = MCurStore(session_dir)
            current_state = current_store.get_state()
            current_text_ready = bool(
                current_state.get("current_text_ready")
                or current_state.get("audio_current_ready")
                or int(current_state.get("transcript_segment_count", 0) or 0) > 0
            )
            current_ready = bool((current_state.get("mcur_ready") or current_text_ready) and not current_store.is_stale(current_state))
        except Exception:
            current_ready = False
            current_text_ready = False
        try:
            transcript_state = read_json(session_dir / "stream" / "transcript" / "partial_transcript_state.json", default={})
            partial_transcript_ready = bool(isinstance(transcript_state, dict) and int(transcript_state.get("segment_count", 0) or 0) > 0)
        except Exception:
            partial_transcript_ready = False
        try:
            frame_event_state = read_json(session_dir / "stream" / "frame_event_state.json", default={})
            frame_open_event_ready = bool(isinstance(frame_event_state, dict) and isinstance(frame_event_state.get("open_event"), dict) and frame_event_state.get("open_event"))
        except Exception:
            frame_open_event_ready = False
        try:
            from harnesses.em2mem_online.query.query_engine import _is_memory_status_question

            memory_status_question = _is_memory_status_question(request.question)
        except Exception:
            memory_status_question = False
    if not memory_config.exists() and not short_term_ready and not current_ready and not current_text_ready and not partial_transcript_ready and not frame_open_event_ready and not memory_status_question:
        status = read_json(session_dir / "status.json", default={}) if session_dir.exists() else {}
        content = {
            "status": "not_ready",
            "message": "memory is not ready and short-term/current memory is not ready",
            "stage": status.get("stage") if isinstance(status, dict) else None,
            "progress": status.get("progress") if isinstance(status, dict) else None,
            "long_term_ready": False,
            "short_term_ready": False,
            "current_ready": False,
            "current_text_ready": current_text_ready,
            "partial_transcript_ready": partial_transcript_ready,
            "frame_open_event_ready": False,
        }
        response_mode = str(request.response_mode or "legacy").strip().lower()
        stream_task_id = None
        if response_mode in {"stream", "streaming", "progressive"}:
            stream_task_id = _record_failed_stream_query_task(
                session_id,
                request,
                content["message"],
                result=content,
                allow_inactive_session=allow_inactive_session,
                task_source=f"{task_source}_stream" if task_source != "api" else "api_stream",
            )
        common._append_qa_history_safe(
            session_id,
            question=request.question,
            client_source=request.client_source,
            input_method=request.input_method,
            status="failed",
            error=content["message"],
            task_id=stream_task_id,
            response_mode=response_mode,
            metadata={"stage": content.get("stage"), "progress": content.get("progress")},
        )
        if response_mode in {"stream", "streaming", "progressive"}:
            return _stream_error_response(session_id, request.question, content["message"], result=content)
        return JSONResponse(status_code=409, content=content)

    response_mode = str(request.response_mode or "legacy").strip().lower()
    if response_mode in {"stream", "streaming", "progressive"}:
        stream_task_source = f"{task_source}_stream" if task_source != "api" else "api_stream"
        return await _ask_streaming_response(
            session_id,
            request,
            api_base_url=common._api_base_url(http_request),
            allow_inactive_session=allow_inactive_session,
            task_source=stream_task_source,
        )
    if response_mode not in {"legacy", "json", "polling"}:
        return JSONResponse(status_code=400, content={"status": "error", "message": "response_mode must be legacy or stream"})

    mode = (request.mode or common._env_str("EM2MEM_ASK_DEFAULT_MODE", "async")).strip().lower()
    if mode not in {"sync", "async"}:
        return JSONResponse(status_code=400, content={"status": "error", "message": "mode must be sync or async"})
    long_term_retrieval_scheme = normalize_long_term_retrieval_scheme(
        request.long_term_retrieval_scheme or request.retrieval_scheme
    )

    if mode == "async":
        task_path = enqueue_query_task(
            project_root=common.PROJECT_ROOT,
            session_id=session_id,
            question=request.question,
            top_k=request.top_k,
            retrieval_mode=request.retrieval_mode,
            use_image_evidence=request.use_image_evidence,
            max_image_frames=request.max_image_frames,
            max_image_evidence=request.max_image_evidence,
            text_top_k=request.text_top_k,
            visual_top_k=request.visual_top_k,
            final_evidence_k=request.final_evidence_k,
            memory_mode=request.memory_mode,
            use_interaction_cache=request.use_interaction_cache,
            cache_mode=request.cache_mode,
            use_current=request.use_current,
            use_short_term=request.use_short_term,
            use_long_term=request.use_long_term,
            debug_router=request.debug_router,
            long_term_retrieval_scheme=long_term_retrieval_scheme,
            retrieval_scheme=request.retrieval_scheme,
            client_source=request.client_source,
            input_method=request.input_method,
            answer_tts=request.answer_tts,
            allow_inactive_session=allow_inactive_session,
            task_source=task_source,
        )
        task_id = task_path.stem
        stream_context = None
        try:
            from harnesses.em2mem_online.query.stream_query_context import load_stream_query_context

            stream_context = load_stream_query_context(session_id, sessions_root=common.ONLINE_SESSIONS_DIR, project_root=common.PROJECT_ROOT, question=request.question)
        except Exception:
            stream_context = None
        return JSONResponse(
            status_code=202,
            content={
                "status": "queued",
                "mode": "async",
                "response_mode": "legacy",
                "session_id": session_id,
                "task_id": task_id,
                "task_path": str(task_path),
                "result_url": f"/query_task/{task_id}",
                "long_term_retrieval_scheme": long_term_retrieval_scheme,
                "stream_context": stream_context,
            },
        )

    if not common._env_bool("EM2MEM_ENABLE_SYNC_ASK", True):
        return JSONResponse(
            status_code=403,
            content={
                "status": "error",
                "message": "Synchronous /ask is disabled. Use mode=async and run the query worker on the compute node.",
            },
        )

    sync_task = _new_direct_query_task(
        session_id,
        request,
        long_term_retrieval_scheme,
        allow_inactive_session=allow_inactive_session,
        task_source=f"{task_source}_sync" if task_source != "api" else "api_sync",
        response_mode="legacy",
    )

    api_base_url = common._api_base_url(http_request)
    return await common._run_serial_sync_ask(lambda: _execute_sync_ask(
        session_id,
        request,
        long_term_retrieval_scheme,
        sync_task,
        api_base_url=api_base_url,
    ))


def _execute_sync_ask(
    session_id: str,
    request: schemas.AskRequest,
    long_term_retrieval_scheme: str,
    sync_task: dict[str, Any],
    *,
    api_base_url: str,
) -> JSONResponse:
    try:
        from harnesses.em2mem_online.query import query_session

        result = query_session(
            session_id=session_id,
            question=request.question,
            sessions_root=common.ONLINE_SESSIONS_DIR,
            top_k=request.top_k,
            retrieval_mode=request.retrieval_mode,
            use_image_evidence=request.use_image_evidence,
            max_image_frames=request.max_image_frames,
            max_image_evidence=request.max_image_evidence,
            text_top_k=request.text_top_k,
            visual_top_k=request.visual_top_k,
            final_evidence_k=request.final_evidence_k,
            memory_mode=request.memory_mode,
            use_interaction_cache=request.use_interaction_cache,
            cache_mode=request.cache_mode,
            use_current=request.use_current,
            use_short_term=request.use_short_term,
            use_long_term=request.use_long_term,
            debug_router=request.debug_router,
            long_term_retrieval_scheme=long_term_retrieval_scheme,
        )
        try:
            from harnesses.em2mem_online.query.stream_query_context import load_stream_query_context

            stream_context = load_stream_query_context(session_id, sessions_root=common.ONLINE_SESSIONS_DIR, project_root=common.PROJECT_ROOT, question=request.question)
            if stream_context and not result.get("stream_context"):
                result["stream_context"] = stream_context
        except Exception:
            pass
        final_status = "done" if result.get("status") == "ok" else "failed"
        error_message = None if final_status == "done" else str(result.get("message") or result.get("status"))
        result["response_mode"] = "legacy"
        result = _attach_answer_audio_for_response(
            result,
            session_id,
            request,
            task_id=str(sync_task["task_id"]),
        )
        _finish_stream_query_task(sync_task, final_status, result=result, error=error_message)
        result = common._augment_evidence_frames_for_response(result, session_id, api_base_url=api_base_url)
        common._append_qa_history_safe(
            session_id,
            question=request.question,
            answer=str(result.get("answer") or result.get("answer_text") or ""),
            client_source=request.client_source,
            input_method=request.input_method,
            status=final_status,
            error=error_message or "",
            task_id=sync_task["task_id"],
            response_mode="legacy",
            metadata={"long_term_retrieval_scheme": long_term_retrieval_scheme},
        )
        return JSONResponse(status_code=200, content=result)
    except Exception as exc:
        _finish_stream_query_task_failure(sync_task, str(exc))
        common._append_qa_history_safe(
            session_id,
            question=request.question,
            client_source=request.client_source,
            input_method=request.input_method,
            status="failed",
            error=str(exc),
            task_id=sync_task["task_id"],
            response_mode="legacy",
            metadata={"long_term_retrieval_scheme": long_term_retrieval_scheme},
        )
        return JSONResponse(
            status_code=500,
            content={"status": "error", "message": str(exc)},
        )

async def _run_voice_question_asr_via_worker(
    *,
    session_id: str,
    stream_id: str,
    question_id: str,
    audio_path: Path,
    output_srt: Path,
    output_json: Path,
    duration_ms: int | None,
    timing_id: str | None = None,
    timing_start: float | None = None,
) -> list[dict[str, Any]]:
    timeout_seconds = float(os.getenv("EM2MEM_VOICE_QUESTION_WORKER_ASR_TIMEOUT", "25") or 25)
    if timeout_seconds <= 0:
        raise RuntimeError("voice question worker ASR disabled by timeout")

    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    upload_rel = audio_path.relative_to(session_dir).as_posix()
    upload_chunk_id = f"voice_question_{question_id}"
    enqueue_started_at = time.perf_counter()
    task_path = enqueue_stream_asr_task(
        common.PROJECT_ROOT,
        session_id=session_id,
        stream_id=stream_id,
        upload_chunk_id=upload_chunk_id,
        upload_chunk_index=-1,
        upload_chunk_path=upload_rel,
        global_start_time=0.0,
        global_end_time=round(float(duration_ms or 0) / 1000.0, 3),
        asr_backend=os.getenv("EM2MEM_VOICE_QUESTION_ASR_BACKEND", "whisperx"),
        reason="voice_question",
        force=True,
        source="voice_question",
        window_id=upload_chunk_id,
        duration_ms=duration_ms,
        input_source="rokid_audio_question",
    )
    task_name = task_path.name
    common._vq_timing_log(
        "asr_task_enqueued",
        request_id=timing_id,
        session_id=session_id,
        audio_question_id=question_id,
        task_name=task_name,
        backend=os.getenv("EM2MEM_VOICE_QUESTION_ASR_BACKEND", "whisperx"),
        stage_ms=common._vq_timing_ms(enqueue_started_at),
        elapsed_from_request_ms=common._vq_timing_ms(timing_start),
    )
    dirs = get_queue_dirs(common.PROJECT_ROOT)
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    wait_started_at = time.perf_counter()
    poll_count = 0
    while asyncio.get_running_loop().time() < deadline:
        poll_count += 1
        done_path = dirs["stream_asr_done"] / task_name
        if done_path.exists():
            payload = read_json(done_path, default={})
            result = payload.get("result") if isinstance(payload, dict) else {}
            segments = result.get("segments") if isinstance(result, dict) else None
            if not isinstance(segments, list):
                segments = read_json(output_json, default=[])
            if not isinstance(segments, list):
                return []
            task_created_at = common._vq_datetime(payload.get("created_at") if isinstance(payload, dict) else None)
            task_claimed_at = common._vq_datetime(payload.get("claimed_at") if isinstance(payload, dict) else None)
            task_updated_at = common._vq_datetime(payload.get("updated_at") if isinstance(payload, dict) else None)
            common._vq_timing_log(
                "asr_task_done_seen",
                request_id=timing_id,
                session_id=session_id,
                audio_question_id=question_id,
                task_name=task_name,
                polls=poll_count,
                wait_ms=common._vq_timing_ms(wait_started_at),
                task_queue_wait_ms=common._vq_delta_ms(task_created_at, task_claimed_at),
                task_worker_ms=common._vq_delta_ms(task_claimed_at, task_updated_at),
                task_total_ms=common._vq_delta_ms(task_created_at, task_updated_at),
                elapsed_from_request_ms=common._vq_timing_ms(timing_start),
                segment_count=len(segments),
            )
            for segment in segments:
                if isinstance(segment, dict) and isinstance(segment.get("text"), str):
                    segment["text"] = simplify_chinese_text(segment["text"])
            return segments

        failed_path = dirs["stream_asr_failed"] / task_name
        if failed_path.exists():
            payload = read_json(failed_path, default={})
            detail = ""
            if isinstance(payload, dict):
                detail = str(payload.get("error") or payload.get("message") or "")
            raise RuntimeError(detail or "voice question worker ASR failed")

        await asyncio.sleep(0.25)

    raise TimeoutError(f"voice question worker ASR timed out after {timeout_seconds:.1f}s")
