import os
from datetime import datetime
from datetime import timezone
from pathlib import Path
from typing import Any
from typing import Optional
from uuid import uuid4
from fastapi.responses import JSONResponse
from harnesses.em2mem_online.preprocess.io_utils import read_json
from harnesses.em2mem_online.preprocess.io_utils import utc_now_iso
from harnesses.em2mem_online.preprocess.io_utils import write_json_atomic
from harnesses.em2mem_online.preprocess.io_utils import write_status
from services.em2mem import answering
from services.em2mem import common
from services.em2mem import schemas


def _active_rokid_session_file() -> Path:
    return common.PROJECT_ROOT / common.ROKID_ACTIVE_SESSION_PATH


def _read_active_rokid_session() -> dict[str, Any]:
    payload = read_json(_active_rokid_session_file(), default={})
    return payload if isinstance(payload, dict) else {}


def _write_active_rokid_session(session_id: str, *, input_mode: str, reason: str = "rokid_stream_start") -> dict[str, Any]:
    payload = {
        "active_session_id": session_id,
        "session_id": session_id,
        "input_mode": input_mode,
        "updated_at": utc_now_iso(),
        "reason": reason,
    }
    write_json_atomic(_active_rokid_session_file(), payload)
    return payload


def _clear_active_rokid_session(session_id: str | None = None, *, reason: str = "rokid_stream_end") -> dict[str, Any]:
    previous = _read_active_rokid_session()
    previous_session_id = str(previous.get("active_session_id") or previous.get("session_id") or "").strip()
    if session_id and previous_session_id and previous_session_id != session_id:
        return {
            "active_session_id": previous_session_id,
            "cleared": False,
            "cleared_session_id": None,
            "updated_at": utc_now_iso(),
            "reason": "active_rokid_session_mismatch",
        }
    payload = {
        "active_session_id": None,
        "session_id": None,
        "cleared": True,
        "cleared_session_id": previous_session_id or None,
        "updated_at": utc_now_iso(),
        "reason": reason,
    }
    write_json_atomic(_active_rokid_session_file(), payload)
    return payload


def _is_terminal_stream_status(stream_state: dict[str, Any]) -> bool:
    status = str(stream_state.get("stream_status") or stream_state.get("status") or "").strip().lower()
    return status in {"ended", "stopped", "aborted", "cancelled", "canceled", "failed"}


def _is_rokid_stream_state(stream_state: dict[str, Any]) -> bool:
    try:
        from harnesses.em2mem_online.streaming.pipeline.rokid_ingest import is_rokid_input_mode

        return is_rokid_input_mode(stream_state.get("input_mode"))
    except Exception:
        return str(stream_state.get("input_mode") or "").strip().lower().startswith("rokid_")


def _is_rokid_glass_stream_state(stream_state: dict[str, Any]) -> bool:
    if not _is_rokid_stream_state(stream_state):
        return False
    metadata = stream_state.get("metadata") if isinstance(stream_state.get("metadata"), dict) else {}
    source = str(metadata.get("source") or "").strip().lower()
    client = str(metadata.get("client") or "").strip().lower()
    device_id = str(metadata.get("device_id") or "").strip().lower()
    if source == "web_frontend" or client == "web_frontend" or device_id.startswith("rokid_web"):
        return False
    return True


def _parse_utc_datetime(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        text = str(value).strip()
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc)
    except Exception:
        return None


def _rokid_live_inactive_reason(session_dir: Path, input_mode: str, live_ingest: dict[str, Any] | None = None) -> str:
    if input_mode != "rokid_live_rtmp":
        return ""
    state = live_ingest if isinstance(live_ingest, dict) else {}
    if not state:
        state = read_json(session_dir / "stream" / "live_ingest_state.json", default={})
        if not isinstance(state, dict):
            state = {}
    status = str(state.get("status") or "").strip().lower()
    if status in {"failed", "aborted", "cancelled", "canceled"}:
        return f"live_ingest_{status}"
    try:
        frames_ingested = int(state.get("frames_ingested", 0) or 0)
    except Exception:
        frames_ingested = 0
    last_frame_at = _parse_utc_datetime(state.get("last_frame_at"))
    if frames_ingested > 0 and last_frame_at:
        stale_seconds = float(os.getenv("EM2MEM_ROKID_ACTIVE_STALE_SECONDS", "45") or 45)
        age_seconds = (datetime.now(timezone.utc) - last_frame_at).total_seconds()
        if age_seconds > stale_seconds:
            return "live_ingest_stale"
    return ""


def _find_latest_active_rokid_session_id() -> str | None:
    if not common.ONLINE_SESSIONS_DIR.exists():
        return None
    candidates: list[tuple[float, str]] = []
    for session_dir in common.ONLINE_SESSIONS_DIR.iterdir():
        if not session_dir.is_dir() or not common._valid_session_id(session_dir.name):
            continue
        stream_state = read_json(session_dir / "stream" / "stream_state.json", default={})
        if not isinstance(stream_state, dict) or not _is_rokid_glass_stream_state(stream_state) or _is_terminal_stream_status(stream_state):
            continue
        input_mode = str(stream_state.get("input_mode") or "").strip()
        if _rokid_live_inactive_reason(session_dir, input_mode):
            continue
        try:
            updated = (session_dir / "stream" / "stream_state.json").stat().st_mtime
        except Exception:
            updated = session_dir.stat().st_mtime
        candidates.append((float(updated), session_dir.name))
    if not candidates:
        return None
    return sorted(candidates, reverse=True)[0][1]


def _build_active_rokid_response(session_id: str, *, source: str = "active_rokid_session") -> dict[str, Any]:
    if not common._valid_session_id(session_id):
        return {"status": "invalid_active_session", "active": False, "session_id": session_id}
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return {"status": "missing_session", "active": False, "session_id": session_id}
    stream_state = read_json(session_dir / "stream" / "stream_state.json", default={})
    if not isinstance(stream_state, dict):
        stream_state = {}
    input_mode = str(stream_state.get("input_mode") or "").strip()
    if not _is_rokid_stream_state(stream_state):
        return {"status": "wrong_input_mode", "active": False, "session_id": session_id, "input_mode": input_mode or None}
    if not _is_rokid_glass_stream_state(stream_state):
        _clear_active_rokid_session(session_id, reason="frontend_created_session")
        return {"status": "frontend_created_session", "active": False, "session_id": session_id, "input_mode": input_mode or None}
    if _is_terminal_stream_status(stream_state):
        _clear_active_rokid_session(session_id, reason="terminal_stream_status")
        return {
            "status": str(stream_state.get("stream_status") or stream_state.get("status") or "ended"),
            "active": False,
            "session_id": session_id,
            "input_mode": input_mode,
        }
    try:
        from harnesses.em2mem_online.streaming.pipeline.stream_status import build_stream_status

        status_payload = build_stream_status(common.PROJECT_ROOT, session_dir)
    except Exception as exc:
        status_payload = {"status_error": str(exc), "stream_status": stream_state.get("status"), "input_mode": input_mode}
    metadata = stream_state.get("metadata") if isinstance(stream_state.get("metadata"), dict) else {}
    live = status_payload.get("live") if isinstance(status_payload.get("live"), dict) else {}
    webrtc = status_payload.get("webrtc") if isinstance(status_payload.get("webrtc"), dict) else {}
    live_ingest = status_payload.get("live_ingest") if isinstance(status_payload.get("live_ingest"), dict) else {}
    inactive_reason = _rokid_live_inactive_reason(session_dir, input_mode, live_ingest)
    if inactive_reason:
        _clear_active_rokid_session(session_id, reason=inactive_reason)
        return {
            "status": inactive_reason,
            "active": False,
            "session_id": session_id,
            "input_mode": input_mode,
            "stream_status": status_payload.get("stream_status") or stream_state.get("status"),
            "live_ingest": live_ingest,
            "message": "Rokid RTMP session is no longer producing live frames; start recording on the glasses again.",
        }
    stream_name = live.get("stream_name") or live.get("streamName") or webrtc.get("stream_name") or webrtc.get("streamName")
    push_url = live.get("push_url_public") or live.get("pushUrlPublic") or live.get("push_url") or live.get("pushUrl")
    webrtc_play_url = live.get("webrtc_play_url_public") or live.get("webrtcPlayUrlPublic") or webrtc.get("webrtc_play_url_public") or webrtc.get("webrtcPlayUrlPublic")
    return {
        "status": "ok",
        "active": True,
        "source": source,
        "session_id": session_id,
        "stream_id": stream_state.get("stream_id") or status_payload.get("stream_id"),
        "input_mode": input_mode,
        "stream_status": status_payload.get("stream_status") or stream_state.get("status"),
        "metadata": metadata,
        "owner_id": metadata.get("owner_id"),
        "device_id": metadata.get("device_id"),
        "device_type": metadata.get("device_type", "rokid"),
        "frame_upload_url": f"/rokid/{session_id}/frame",
        "audio_upload_url": f"/rokid/{session_id}/audio_chunk",
        "status_url": f"/rokid/{session_id}/status",
        "ask_stream_url": f"/ask/{session_id}/stream",
        "live_ingest_start_url": f"/rokid/{session_id}/live/ingest/start" if input_mode == "rokid_live_rtmp" else None,
        "live_ingest_stop_url": f"/rokid/{session_id}/live/ingest/stop" if input_mode == "rokid_live_rtmp" else None,
        "push_url": push_url,
        "stream_name": stream_name,
        "webrtc_play_url_public": webrtc_play_url,
        "can_ask": bool(status_payload.get("can_ask")),
        "rokid": status_payload.get("rokid"),
        "live": live,
        "webrtc": webrtc,
        "live_ingest": live_ingest,
        "frame_stream": status_payload.get("frame_stream"),
        "audio_stream": status_payload.get("audio_stream"),
        "memory": status_payload.get("memory"),
        "stream": status_payload,
    }


async def _start_stream_session(
    request: schemas.StreamStartRequest,
    *,
    route_kind: str = "stream",
    forced_input_mode: Optional[str] = None,
    allow_rokid: bool = False,
    query_warmup_session_id: Optional[str] = None,
    query_warmup_reason: Optional[str] = None,
    query_warmup_wait_for_memory: bool = False,
) -> JSONResponse:
    try:
        from harnesses.em2mem_online.streaming.pipeline.live_rtmp import (
            build_webrtc_whip_live_source,
            build_live_source,
            live_rtmp_config,
            make_stream_name,
            public_webrtc_status_block,
            save_live_source,
            stream_state_live_block,
            webrtc_whip_config,
        )
        from harnesses.em2mem_online.streaming.pipeline.frame_stream import (
            FrameStreamStore,
            frame_stream_input_mode,
            is_frame_stream_mode,
            public_frame_stream_status_block,
        )
        from harnesses.em2mem_online.streaming.pipeline.audio_stream import AudioStreamStore, public_audio_stream_status_block
        from harnesses.em2mem_online.streaming.pipeline.rokid_ingest import (
            ROKID_LIVE_RTMP_INPUT_MODE,
            ROKID_INPUT_MODE,
            default_rokid_metadata,
            initialize_rokid_state,
            is_rokid_input_mode,
            public_rokid_start_block,
        )
        from harnesses.em2mem_online.memory.short_term.stream_chunk_manager import StreamChunkManager

        input_mode = frame_stream_input_mode(forced_input_mode or request.input_mode)
        live_input_modes = {"live_pusher_rtmp", "web_webrtc_whip", ROKID_LIVE_RTMP_INPUT_MODE}
        stream_input_modes = {"chunk", "live_pusher_rtmp", "web_webrtc_whip", "frame_audio_stream"}
        rokid_input_modes = {ROKID_INPUT_MODE, ROKID_LIVE_RTMP_INPUT_MODE}
        supported_modes = stream_input_modes | (rokid_input_modes if allow_rokid else set())
        if input_mode in rokid_input_modes and not allow_rokid:
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "message": "Rokid input modes are served by /rokid/stream/start. Use the dedicated Rokid API instead of /stream/start.",
                    "input_mode": input_mode,
                    "rokid_start_url": "/rokid/stream/start",
                },
            )
        if input_mode not in supported_modes:
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "message": f"unsupported input_mode: {request.input_mode}",
                    "supported_input_modes": sorted(supported_modes | {"frame_stream"}),
                },
            )
        live_config = live_rtmp_config()
        whip_config = webrtc_whip_config()
        if input_mode in {"live_pusher_rtmp", ROKID_LIVE_RTMP_INPUT_MODE} and not bool(live_config.get("enabled")):
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "message": f"{input_mode} is disabled; set EM2MEM_LIVE_RTMP_ENABLED=1 to enable RTMP push URL creation",
                    "input_mode": input_mode,
                    "live": {
                        "enabled": False,
                        "protocol": live_config.get("scheme", "rtmp"),
                        "domain": live_config.get("domain"),
                        "app": live_config.get("app"),
                    },
                },
            )
        if input_mode == "web_webrtc_whip" and not bool(whip_config.get("enabled")):
            return JSONResponse(
                status_code=400,
                content={
                    "status": "error",
                    "message": "web_webrtc_whip is disabled; set EM2MEM_WEBRTC_WHIP_ENABLED=1 to enable WHIP URL creation",
                    "input_mode": input_mode,
                    "webrtc": {
                        "enabled": False,
                        "protocol": "whip",
                        "domain": whip_config.get("domain"),
                        "app": whip_config.get("app"),
                    },
                },
            )

        metadata = default_rokid_metadata(request.metadata, input_mode=input_mode) if is_rokid_input_mode(input_mode) else dict(request.metadata or {})
        metadata["input_mode"] = input_mode
        metadata["api_namespace"] = route_kind
        if request.owner_id:
            metadata["owner_id"] = str(request.owner_id)
        if request.device_id:
            metadata["device_id"] = str(request.device_id)
        if request.device_type:
            metadata["device_type"] = str(request.device_type)
        elif route_kind == "stream" and input_mode == "frame_audio_stream":
            metadata.setdefault("device_type", "phone")
        requested_sid = (request.session_id or "").strip() or None
        if requested_sid is not None:
            if not common._valid_session_id(requested_sid):
                return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
            session_dir = common.ONLINE_SESSIONS_DIR / requested_sid
            if not session_dir.exists():
                return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {requested_sid}"})
            session_id = requested_sid
        else:
            created = common.create_online_session(
                source="stream",
                original_filename=None,
                metadata=metadata,
            )
            session_id = str(created["session_id"])
            session_dir = Path(created["session_dir"])

        manager = StreamChunkManager(session_dir)
        processing_seconds = float(os.getenv("EM2MEM_STREAM_PROCESSING_CHUNK_SECONDS") or request.chunk_duration or 5.0)
        stream_state = manager.init_stream(
            chunk_duration=max(0.1, processing_seconds),
            metadata=metadata,
        )
        live_source = None
        if input_mode in live_input_modes:
            stream_name = make_stream_name(session_id)
            if input_mode == "web_webrtc_whip":
                live_source = build_webrtc_whip_live_source(
                    session_id=session_id,
                    stream_id=str(stream_state.get("stream_id") or ""),
                    stream_name=stream_name,
                    whip_config=whip_config,
                    rtmp_config=live_config,
                )
            else:
                live_source = build_live_source(
                    session_id=session_id,
                    stream_id=str(stream_state.get("stream_id") or ""),
                    stream_name=stream_name,
                    input_mode=input_mode,
                    config=live_config,
                )
            save_live_source(session_dir, live_source)
            try:
                from harnesses.em2mem_online.streaming.pipeline.live_ingest import initialize_live_ingest_state, public_live_ingest_status_block

                initialize_live_ingest_state(
                    session_dir,
                    stream_id=str(stream_state.get("stream_id") or ""),
                    source_url=str(live_source.get("pull_url_internal") or live_source.get("pull_url_public") or ""),
                    frame_fps=float(os.getenv("EM2MEM_LIVE_INGEST_FRAME_FPS", "1") or 1),
                    audio_segment_ms=int(os.getenv("EM2MEM_LIVE_INGEST_AUDIO_SEGMENT_MS", "1500") or 1500),
                    source="srs_webrtc_whip" if input_mode == "web_webrtc_whip" else "srs_rtmp",
                    input_mode=input_mode,
                    status="not_started",
                )
                live_ingest_response = public_live_ingest_status_block(session_dir)
            except Exception:
                live_ingest_response = {"status": "not_started"}

            def _set_live_state(state: dict[str, Any]) -> None:
                state["input_mode"] = input_mode
                state.setdefault("metadata", {}).update(metadata)
                state["live"] = stream_state_live_block(live_source or {})

            stream_state, _ = manager.update_stream_state_locked(_set_live_state)
        else:
            live_ingest_response = {"status": "not_started"}
            def _set_chunk_mode(state: dict[str, Any]) -> None:
                state["input_mode"] = input_mode
                state.setdefault("metadata", {}).update(metadata)

            stream_state, _ = manager.update_stream_state_locked(_set_chunk_mode)
        if is_frame_stream_mode(input_mode):
            frame_store = FrameStreamStore(session_dir)
            frame_store.initialize(
                stream_id=str(stream_state.get("stream_id") or ""),
                input_mode=input_mode,
            )
            frame_response = frame_store.public_status(input_mode=input_mode)
            audio_store = AudioStreamStore(session_dir)
            audio_store.initialize(
                stream_id=str(stream_state.get("stream_id") or ""),
                input_mode=input_mode,
            )
            audio_response = audio_store.public_status(input_mode=input_mode)

            def _set_frame_stream_state(state: dict[str, Any]) -> None:
                state["input_mode"] = input_mode
                state["frame_stream"] = frame_response
                state["audio_stream"] = audio_response

            stream_state, _ = manager.update_stream_state_locked(_set_frame_stream_state)
        else:
            frame_response = public_frame_stream_status_block(session_dir, input_mode=input_mode)
            audio_response = public_audio_stream_status_block(session_dir, input_mode=input_mode)
        rokid_response = None
        active_rokid_session = None
        if is_rokid_input_mode(input_mode):
            initialize_rokid_state(
                session_dir,
                stream_id=str(stream_state.get("stream_id") or ""),
                metadata=metadata,
                input_mode=input_mode,
            )
            rokid_response = public_rokid_start_block(metadata, input_mode=input_mode)
            if _is_rokid_glass_stream_state({"input_mode": input_mode, "metadata": metadata}):
                active_rokid_session = _write_active_rokid_session(session_id, input_mode=input_mode, reason="rokid_stream_start")
        active_cleanup = None
        if common._env_bool("EM2MEM_SINGLE_ACTIVE_SESSION", False):
            from harnesses.em2mem_online.streaming.pipeline.active_session import clear_old_session_tasks, write_active_session

            write_active_session(common.PROJECT_ROOT, session_id, reason="stream_start")
            active_cleanup = clear_old_session_tasks(common.PROJECT_ROOT, keep_session_id=session_id, reason="stream_start")
        write_status(
            session_dir=session_dir,
            session_id=session_id,
            status="streaming",
            stage="stream_started",
            progress=0,
            error=None,
        )
        video_path = session_dir / "input.mp4"
        live_response = stream_state_live_block(live_source or {}) if live_source else {
            "enabled": False,
            "input_mode": "chunk",
            "push_url_available": False,
            "ingest_status": None,
            "last_frame_at": None,
            "last_audio_at": None,
            "srs_checked": False,
            "srs_online": None,
        }
        if input_mode not in live_input_modes:
            live_response["input_mode"] = input_mode
        push_url = live_source.get("push_url_public") if isinstance(live_source, dict) else None
        webrtc_response = public_webrtc_status_block(session_dir, stream_state=stream_state)
        route_prefix = "/rokid" if route_kind == "rokid" else "/stream"
        answering._start_query_warmup_thread(
            query_warmup_session_id or session_id,
            reason=query_warmup_reason or f"{route_kind}_start",
            wait_for_memory=query_warmup_wait_for_memory,
        )
        return JSONResponse(
            status_code=200,
            content={
                "status": "stream_started",
                "session_id": session_id,
                "stream_id": stream_state.get("stream_id"),
                "input_mode": input_mode,
                "message": "stream session created",
                "chunk_duration": stream_state.get("chunk_duration"),
                "processing_chunk_seconds": stream_state.get("processing_chunk_seconds", stream_state.get("chunk_duration")),
                "next_expected_chunk_index": stream_state.get("next_expected_chunk_index", 0),
                "next_expected_upload_chunk_index": stream_state.get("next_expected_upload_chunk_index", 0),
                "next_expected_proc_index": stream_state.get("next_expected_proc_index", 0),
                "stream_upload_url": f"{route_prefix}/{session_id}/chunk" if route_kind != "rokid" else None,
                "frame_upload_url": f"{route_prefix}/{session_id}/frame",
                "audio_upload_url": f"{route_prefix}/{session_id}/audio_chunk",
                "push_url": push_url,
                "stream_name": live_source.get("stream_name") if isinstance(live_source, dict) else None,
                "webrtc": webrtc_response,
                "live": live_response,
                "live_ingest": live_ingest_response,
                "live_ingest_available": input_mode in live_input_modes,
                "live_ingest_status": live_ingest_response.get("status"),
                "live_ingest_start_url": f"{route_prefix}/{session_id}/live/ingest/start" if input_mode in live_input_modes else None,
                "live_ingest_stop_url": f"{route_prefix}/{session_id}/live/ingest/stop" if input_mode in live_input_modes else None,
                "frame_stream": frame_response,
                "audio_stream": audio_response,
                "rokid": rokid_response,
                "frame_audio_stream": {"enabled": is_frame_stream_mode(input_mode), "input_mode": input_mode},
                "video_path": str(video_path),
                "size_bytes": video_path.stat().st_size if video_path.exists() else 0,
                "preprocess_queued": False,
                "query_warmup_started": common._env_bool("EM2MEM_QUERY_WARMUP_ON_STREAM_START", True),
                "task_path": None,
                "single_active_session": common._env_bool("EM2MEM_SINGLE_ACTIVE_SESSION", False),
                "active_session_cleanup": active_cleanup,
                "active_rokid_session": active_rokid_session,
                "can_ask": False,
            },
        )
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})


async def _start_rokid_stream_session(request: schemas.StreamStartRequest) -> JSONResponse:
    from harnesses.em2mem_online.streaming.pipeline.rokid_ingest import ROKID_INPUT_MODE, ROKID_INPUT_MODES

    input_mode = str(request.input_mode or ROKID_INPUT_MODE).strip().lower()
    if input_mode not in ROKID_INPUT_MODES:
        return JSONResponse(
            status_code=400,
            content={
                "status": "error",
                "message": f"unsupported rokid input_mode: {request.input_mode}",
                "supported_input_modes": sorted(ROKID_INPUT_MODES),
            },
        )

    from harnesses.em2mem_online.streaming.pipeline.rokid_day import (
        enrich_start_response_for_single_session_day,
        normalize_run_id,
        reserve_single_session_day_run,
        single_session_metadata_patch,
        update_single_session_metadata,
        valid_session_id,
    )

    metadata = dict(request.metadata or {})
    for key in ("parent_session_id", "child_session_id", "is_rokid_day_child", "day_context"):
        metadata.pop(key, None)
    metadata["rokid_session_mode"] = "single_session"

    session_id = str(request.session_id or "").strip()
    if session_id:
        if not valid_session_id(session_id):
            return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
        session_dir = common.ONLINE_SESSIONS_DIR / session_id
        if not session_dir.exists():
            return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    else:
        created = common.create_online_session(
            source="rokid_stream",
            original_filename=None,
            metadata={
                **metadata,
                "source": "rokid_glass",
                "device_type": "rokid",
                "rokid_session_mode": "single_session",
                "created_by": "rokid_stream_start",
            },
        )
        session_id = str(created["session_id"])
        session_dir = Path(created["session_dir"])

    run_id = normalize_run_id(request.run_id or metadata.get("run_id") or uuid4().hex)
    metadata["run_id"] = run_id

    try:
        run, _ = reserve_single_session_day_run(
            session_dir=session_dir,
            session_id=session_id,
            run_id=run_id,
            input_mode=input_mode,
            metadata=metadata,
        )
        metadata.update(single_session_metadata_patch(run))
        metadata["input_mode"] = input_mode
        update_single_session_metadata(session_dir, run)
    except Exception as exc:
        return JSONResponse(status_code=500, content={"status": "error", "message": str(exc)})

    stream_request = schemas.StreamStartRequest(
        session_id=session_id,
        run_id=run_id,
        input_mode=input_mode,
        chunk_duration=request.chunk_duration,
        metadata=metadata,
        owner_id=request.owner_id,
        device_id=request.device_id,
        device_type=request.device_type,
    )
    response = await _start_stream_session(
        stream_request,
        route_kind="rokid",
        forced_input_mode=input_mode,
        allow_rokid=True,
        query_warmup_session_id=session_id,
        query_warmup_reason="rokid_single_session_start",
        query_warmup_wait_for_memory=False,
    )
    content = answering._json_response_content(response)
    if response.status_code < 200 or response.status_code >= 300:
        content = {
            **content,
            "status": content.get("status") or "error",
            "message": content.get("message") or "Rokid stream start failed",
        }
    content = enrich_start_response_for_single_session_day(content, run)
    return JSONResponse(status_code=response.status_code, content=content)


def _require_rokid_session(session_id: str) -> JSONResponse | None:
    if not common._valid_session_id(session_id):
        return JSONResponse(status_code=400, content={"status": "error", "message": "invalid session_id"})
    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    stream_state = read_json(session_dir / "stream" / "stream_state.json", default={})
    if not isinstance(stream_state, dict):
        stream_state = {}
    try:
        from harnesses.em2mem_online.streaming.pipeline.rokid_ingest import is_rokid_input_mode

        input_mode = str(stream_state.get("input_mode") or "")
        if is_rokid_input_mode(input_mode):
            return None
    except Exception:
        input_mode = str(stream_state.get("input_mode") or "")
    return JSONResponse(
        status_code=409,
        content={
            "status": "wrong_input_mode",
            "message": "this session was not started through the Rokid API",
            "session_id": session_id,
            "input_mode": input_mode or None,
            "expected_input_modes": ["rokid_frame_audio", "rokid_live_rtmp"],
        },
    )


def _execute_stream_end(
    session_id: str,
    session_dir: Path,
    request: schemas.StreamEndRequest,
) -> tuple[int, dict[str, Any]]:
    if not common._valid_session_id(session_id):
        return 400, {"status": "error", "message": "invalid session_id"}
    if not session_dir.exists():
        return 404, {"status": "error", "message": f"session not found: {session_id}"}
    try:
        from harnesses.em2mem_online.memory.short_term.stream_chunk_manager import StreamChunkManager

        manager = StreamChunkManager(session_dir)
        existing_state = manager.load_stream_state(default={})
        if isinstance(existing_state, dict) and _is_terminal_stream_status(existing_state):
            summary = manager.summary()
            return 200, {
                "status": "stream_ended",
                "session_id": session_id,
                "stream_id": existing_state.get("stream_id"),
                "final_chunk_index": existing_state.get("final_chunk_index"),
                "close_open_event": bool(request.close_open_event),
                "task_created": False,
                "task_id": existing_state.get("stream_end_task_id"),
                "task_path": existing_state.get("stream_end_task_path"),
                "received_chunk_count": summary.get("received_chunk_count", 0),
                "processed_chunk_count": summary.get("processed_chunk_count", 0),
                "failed_chunk_count": len(summary.get("failed_chunks", []) or []),
                "open_event_closed": True,
                "frame_open_event_closed": False,
                "frame_mst": None,
                "frame_mst_error": None,
                "can_ask": True,
                "active_session_cleared": None,
                "active_rokid_session_cleared": None,
                "already_terminal": True,
                "stream_status": str(existing_state.get("status") or ""),
            }
        state = manager.mark_stream_ending(final_chunk_index=request.final_chunk_index, close_open_event=request.close_open_event)
        task_path = manager.enqueue_stream_end_if_ready(common.PROJECT_ROOT)
        frame_mst_result = None
        frame_mst_error = None
        try:
            from harnesses.em2mem_online.streaming.pipeline.frame_stream import frame_stream_input_mode, is_frame_stream_mode

            if request.close_open_event and is_frame_stream_mode(frame_stream_input_mode(state.get("input_mode"))) and common._env_bool("EM2MEM_FRAME_STREAM_ENABLE_MST", True):
                from harnesses.em2mem_online.memory.short_term.frame_stream_event_builder import FrameStreamMicroEventBuilder

                frame_mst_result = FrameStreamMicroEventBuilder(session_dir).close_open_event(
                    project_root=common.PROJECT_ROOT,
                    enqueue_refine=common._env_bool("EM2MEM_FRAME_STREAM_ENQUEUE_REFINE", True),
                    reason="stream_end",
                )
                from harnesses.em2mem_online.streaming.pipeline.runtime_state import refresh_session_pipeline_state

                refresh_session_pipeline_state(session_dir)
                if (frame_mst_result or {}).get("status") == "ignored_short_event":
                    common._append_timeline_event_safe(
                        session_dir,
                        "frame_mst_ignored_short_event",
                        metadata={"reason": "stream_end"},
                    )
                if int((frame_mst_result or {}).get("closed_event_count", 0) or 0) > 0:
                    common._append_timeline_event_safe(
                        session_dir,
                        "frame_mst_closed",
                        metadata={
                            "reason": "stream_end",
                            "closed_event_ids": (frame_mst_result or {}).get("closed_event_ids", []),
                            "refine_task_paths": (frame_mst_result or {}).get("refine_task_paths", []),
                        },
                    )
                    if (frame_mst_result or {}).get("refine_task_paths"):
                        common._append_timeline_event_safe(
                            session_dir,
                            "frame_mst_refine_queued",
                            metadata={"refine_task_paths": (frame_mst_result or {}).get("refine_task_paths", [])},
                        )
        except Exception as exc:
            frame_mst_error = str(exc)
            print(f"[frame_stream] stream_end M_st close failed session_id={session_id}: {exc}", flush=True)
        summary = manager.summary()

        common._append_timeline_event_safe(
            session_dir,
            "stream_end_requested",
            metadata={"final_chunk_index": state.get("final_chunk_index"), "task_id": task_path.stem if task_path else state.get("stream_end_task_id")},
        )
        write_status(
            session_dir=session_dir,
            session_id=session_id,
            status="streaming",
            stage="stream_ending",
            progress=0,
            error=None,
        )
        active_session_cleared = None
        active_rokid_session_cleared = None
        if _is_rokid_stream_state(state):
            active_rokid_session_cleared = _clear_active_rokid_session(session_id, reason="stream_end")
        if common._env_bool("EM2MEM_SINGLE_ACTIVE_SESSION", True):
            from harnesses.em2mem_online.streaming.pipeline.active_session import clear_active_session

            active_session_cleared = clear_active_session(common.PROJECT_ROOT, session_id=session_id, reason="stream_end")
        return 200, {
            "status": "stream_ended",
            "session_id": session_id,
            "stream_id": state.get("stream_id"),
            "final_chunk_index": state.get("final_chunk_index"),
            "close_open_event": bool(request.close_open_event),
            "task_created": task_path is not None,
            "task_id": task_path.stem if task_path else state.get("stream_end_task_id"),
            "task_path": str(task_path) if task_path else state.get("stream_end_task_path"),
            "received_chunk_count": summary.get("received_chunk_count", 0),
            "processed_chunk_count": summary.get("processed_chunk_count", 0),
            "failed_chunk_count": len(summary.get("failed_chunks", []) or []),
            "open_event_closed": task_path is not None and bool(request.close_open_event),
            "frame_open_event_closed": bool((frame_mst_result or {}).get("closed_event_count")),
            "frame_mst": frame_mst_result,
            "frame_mst_error": frame_mst_error,
            "can_ask": True,
            "active_session_cleared": active_session_cleared,
            "active_rokid_session_cleared": active_rokid_session_cleared,
        }
    except Exception as exc:
        return 500, {"status": "error", "message": str(exc)}
