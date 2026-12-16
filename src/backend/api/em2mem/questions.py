import json
import time
from typing import Any
from typing import Optional
from fastapi import File
from fastapi import Form
from fastapi import UploadFile
from fastapi import Request as FastAPIRequest
from fastapi.responses import JSONResponse
from fastapi.responses import StreamingResponse
from harnesses.em2mem_online.preprocess.text_normalization import normalize_user_visible_text_fields
from harnesses.em2mem_online.reasoning.qa_history import load_qa_history
from harnesses.em2mem_online.reasoning.qa_history import qa_history_path
from services.em2mem import answering
from services.em2mem import common
from services.em2mem import schemas
from fastapi import APIRouter


router = APIRouter()


@router.post("/stream/{session_id}/audio_question")
async def stream_audio_question(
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
    timing_id = str(getattr(request.state, "vq_timing_id", "") or "")
    timing_start = getattr(request.state, "vq_timing_start", None)
    route_started_at = time.perf_counter()
    common._vq_timing_log(
        "route_enter",
        request_id=timing_id,
        session_id=session_id,
        path=request.url.path,
        elapsed_from_request_ms=common._vq_timing_ms(timing_start),
    )
    try:
        prepare_call_started_at = time.perf_counter()
        prepared, error_response = await answering._prepare_audio_question_transcript(
            session_id=session_id,
            audio=audio,
            duration_ms=duration_ms,
            sample_rate=sample_rate,
            channels=channels,
            sample_width=sample_width,
            encoding=encoding,
            audio_format=audio_format,
            timing_id=timing_id,
            timing_start=timing_start,
        )
        if error_response is not None:
            common._vq_timing_log(
                "prepare_error_response",
                request_id=timing_id,
                session_id=session_id,
                prepare_ms=common._vq_timing_ms(prepare_call_started_at),
                elapsed_from_request_ms=common._vq_timing_ms(timing_start),
                status_code=error_response.status_code,
            )
            return error_response
        common._vq_timing_log(
            "prepare_done",
            request_id=timing_id,
            session_id=session_id,
            audio_question_id=prepared.get("audio_question_id") if isinstance(prepared, dict) else "",
            prepare_ms=common._vq_timing_ms(prepare_call_started_at),
            elapsed_from_request_ms=common._vq_timing_ms(timing_start),
        )
        assert prepared is not None
        question = str(prepared.get("question") or "")
        ask_started_at = time.perf_counter()
        ask_response = await ask_session(
            session_id,
            schemas.AskRequest(
                question=question,
                top_k=top_k,
                mode=mode,
                retrieval_mode=retrieval_mode,
                use_image_evidence=use_image_evidence,
                max_image_evidence=max_image_evidence,
                memory_mode=memory_mode,
                use_current=use_current,
                use_interaction_cache=use_interaction_cache,
                debug_router=debug_router,
                long_term_retrieval_scheme=long_term_retrieval_scheme,
                retrieval_scheme=retrieval_scheme,
                client_source=client_source,
                input_method=input_method,
                answer_tts=answer_tts,
            ),
        )
        common._vq_timing_log(
            "ask_session_returned",
            request_id=timing_id,
            session_id=session_id,
            audio_question_id=prepared.get("audio_question_id") if isinstance(prepared, dict) else "",
            stage_ms=common._vq_timing_ms(ask_started_at),
            elapsed_from_request_ms=common._vq_timing_ms(timing_start),
            status_code=ask_response.status_code,
        )
        content = json.loads(ask_response.body.decode("utf-8")) if ask_response.body else {}
        if isinstance(content, dict):
            content.setdefault("status", "queued")
            content["question"] = question
            content["audio_question_id"] = prepared.get("audio_question_id")
            content["audio_question_duration_ms"] = duration_ms
            content = normalize_user_visible_text_fields(content)
        common._vq_timing_log(
            "route_response_ready",
            request_id=timing_id,
            session_id=session_id,
            audio_question_id=prepared.get("audio_question_id") if isinstance(prepared, dict) else "",
            route_ms=common._vq_timing_ms(route_started_at),
            elapsed_from_request_ms=common._vq_timing_ms(timing_start),
            status_code=ask_response.status_code,
            task_id=content.get("task_id") if isinstance(content, dict) else "",
        )
        return JSONResponse(status_code=ask_response.status_code, content=content)
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc), "session_id": session_id})
    finally:
        if audio is not None:
            await audio.close()


@router.post("/stream/{session_id}/audio_question/stream", response_model=None)
async def stream_audio_question_stream(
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
    async def _events():
        try:
            yield answering._sse_event(
                "transcribing",
                {
                    "type": "transcribing",
                    "status": "running",
                    "session_id": session_id,
                },
            )
            prepared, error_response = await answering._prepare_audio_question_transcript(
                session_id=session_id,
                audio=audio,
                duration_ms=duration_ms,
                sample_rate=sample_rate,
                channels=channels,
                sample_width=sample_width,
                encoding=encoding,
                audio_format=audio_format,
            )
            if error_response is not None:
                payload = answering._json_response_payload(error_response)
                message = str(payload.get("message") or payload.get("status") or "audio question failed")
                yield answering._sse_event(
                    "error",
                    {
                        "type": "error",
                        "status": "error",
                        "message": message,
                        "session_id": session_id,
                        "result": normalize_user_visible_text_fields(payload),
                    },
                )
                yield answering._sse_event(
                    "done",
                    {
                        "type": "done",
                        "status": "error",
                        "message": message,
                        "result": normalize_user_visible_text_fields(payload),
                    },
                )
                return

            assert prepared is not None
            question = str(prepared.get("question") or "")
            yield answering._sse_event(
                "transcript",
                {
                    "type": "transcript",
                    "status": "ok",
                    "session_id": session_id,
                    "question": question,
                    "audio_question_id": prepared.get("audio_question_id"),
                    "audio_question_duration_ms": duration_ms,
                },
            )
            ask_response = await ask_session(
                session_id,
                schemas.AskRequest(
                    question=question,
                    top_k=top_k,
                    response_mode="stream",
                    retrieval_mode=retrieval_mode,
                    use_image_evidence=use_image_evidence,
                    max_image_evidence=max_image_evidence,
                    memory_mode=memory_mode,
                    use_current=use_current,
                    use_interaction_cache=use_interaction_cache,
                    debug_router=debug_router,
                    client_source=client_source,
                    input_method=input_method,
                    answer_tts=answer_tts,
                ),
            )
            if isinstance(ask_response, JSONResponse):
                payload = answering._json_response_payload(ask_response)
                message = str(payload.get("message") or payload.get("status") or "question failed")
                yield answering._sse_event("error", {"type": "error", "status": "error", "message": message, "session_id": session_id})
                yield answering._sse_event("done", {"type": "done", "status": "error", "message": message, "result": normalize_user_visible_text_fields(payload)})
                return

            async for chunk in ask_response.body_iterator:
                yield chunk
        except Exception as exc:
            message = str(exc)
            payload = {
                "status": "error",
                "response_mode": "stream",
                "session_id": session_id,
                "message": message,
                "answer": "",
            }
            yield answering._sse_event("error", {"type": "error", "status": "error", "message": message, "session_id": session_id})
            yield answering._sse_event("done", {"type": "done", "status": "error", "message": message, "result": payload})
        finally:
            if audio is not None:
                await audio.close()

    return StreamingResponse(
        _events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/ask/{session_id}", response_model=None)
async def ask_session(
    session_id: str,
    request: schemas.AskRequest,
    http_request: FastAPIRequest = None,
) -> JSONResponse | StreamingResponse:
    return await answering._handle_ask_session(
        session_id,
        request,
        http_request=http_request,
        allow_inactive_session=False,
        task_source="api",
    )


@router.post("/ask/{session_id}/stream", response_model=None)
async def ask_session_stream(session_id: str, request: schemas.AskRequest) -> StreamingResponse | JSONResponse:
    request.response_mode = "stream"
    response = await ask_session(session_id, request)
    return response


@router.post("/session/{session_id}/ask", response_model=None)
async def ask_historical_session(
    session_id: str,
    request: schemas.AskRequest,
    http_request: FastAPIRequest = None,
) -> JSONResponse | StreamingResponse:
    return await answering._handle_ask_session(
        session_id,
        request,
        http_request=http_request,
        allow_inactive_session=True,
        task_source="session_history_api",
    )


@router.post("/session/{session_id}/ask/stream", response_model=None)
async def ask_historical_session_stream(
    session_id: str,
    request: schemas.AskRequest,
    http_request: FastAPIRequest = None,
) -> StreamingResponse | JSONResponse:
    request.response_mode = "stream"
    return await answering._handle_ask_session(
        session_id,
        request,
        http_request=http_request,
        allow_inactive_session=True,
        task_source="session_history_api",
    )


@router.post("/session/{session_id}/qa_history")
async def append_session_qa_history(session_id: str, request: schemas.QaHistoryAppendRequest) -> JSONResponse:
    if not common._valid_session_id(session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    record = common._append_qa_history_safe(
        session_id,
        question=request.question,
        answer=request.answer,
        client_source=request.client_source,
        input_method=request.input_method,
        status=request.status,
        error=request.error,
        response_mode="manual_record",
        metadata=request.metadata,
    )
    if record is None:
        return JSONResponse(status_code=500, content={"status": "error", "message": "qa history append failed"})
    return JSONResponse(status_code=200, content={"status": "ok", "session_id": session_id, "record": record})


@router.get("/session/{session_id}/qa_history")
async def get_session_qa_history(session_id: str, limit: Optional[int] = None) -> JSONResponse:
    if not common._valid_session_id(session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    history = load_qa_history(session_dir, limit=limit)
    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "session_id": session_id,
            "count": len(history),
            "qa_history_path": str(qa_history_path(session_dir)),
            "items": history,
        },
    )
