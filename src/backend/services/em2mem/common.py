import asyncio
import json
import os
import time
import threading
import hashlib
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import quote
from uuid import uuid4

from fastapi import Request as FastAPIRequest
from fastapi.responses import JSONResponse, Response

import settings as storage_settings
from config_values import env_bool as _env_bool
from config_values import env_str as _env_str
from harnesses.em2mem_online.preprocess.io_utils import read_json, write_json_atomic, write_status
from harnesses.em2mem_online.preprocess.task_queue import ensure_queue_dirs, get_queue_dirs
from harnesses.em2mem_online.streaming.pipeline.stream_timeline import append_timeline_event
from harnesses.em2mem_online.reasoning.qa_history import append_qa_history

# Keep runtime files outside the source tree. An explicit media root also
# determines the directory shared with the ingestion and memory workers.
PROJECT_ROOT = storage_settings.runtime_root()


ONLINE_SESSIONS_DIR = storage_settings.sessions_root()


CHUNK_SIZE_BYTES = 8 * 1024 * 1024


ALLOWED_SESSION_FILE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".mp3", ".wav"}


ANSWER_AUDIO_RESPONSE_KEYS = (
    "answer_audio_url",
    "answer_audio_path",
    "answer_audio_backend",
    "answer_audio_media_type",
    "answer_tts",
)


ROKID_ACTIVE_SESSION_PATH = Path("runtime") / "active_rokid_session.json"


_SYNC_ASK_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="sync-ask")


_SYNC_ASK_SLOT = threading.Lock()


async def _run_serial_sync_ask(work: Callable[[], JSONResponse]) -> JSONResponse:
    while not _SYNC_ASK_SLOT.acquire(blocking=False):
        await asyncio.sleep(0.01)
    try:
        job = _SYNC_ASK_EXECUTOR.submit(work)
    except BaseException:
        _SYNC_ASK_SLOT.release()
        raise
    # A disconnected/cancelled HTTP waiter must not free the slot while its
    # already-running generation or TTS still accesses the shared engine.
    job.add_done_callback(lambda _job: _SYNC_ASK_SLOT.release())
    return await asyncio.wrap_future(job)


VOICE_QUESTION_TIMING_PREFIX = "[DEBUG-vq-timing]"


def _vq_timing_ms(start: float | None) -> int | None:
    if start is None:
        return None
    return int(round((time.perf_counter() - start) * 1000))


def _vq_datetime(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except Exception:
        return None


def _vq_delta_ms(start: datetime | None, end: datetime | None) -> int | None:
    if start is None or end is None:
        return None
    return int(round((end - start).total_seconds() * 1000))


def _vq_timing_log(event: str, **fields: Any) -> None:
    payload: dict[str, Any] = {
        "event": event,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    for key, value in fields.items():
        if value is None:
            continue
        if isinstance(value, (str, int, float, bool)):
            payload[key] = value
        else:
            payload[key] = str(value)
    print(f"{VOICE_QUESTION_TIMING_PREFIX} {json.dumps(payload, ensure_ascii=False, sort_keys=True)}", flush=True)


def _valid_session_id(session_id: str) -> bool:
    return bool(session_id) and all(ch.isalnum() or ch in {"-", "_"} for ch in session_id)


def _api_base_url(request: FastAPIRequest | None = None) -> str:
    if request is None:
        return ""
    try:
        return str(request.base_url).rstrip("/")
    except Exception:
        return ""


def _evidence_frame_path(path: Any) -> str:
    return str(path or "").replace("\\", "/").lstrip("/")


def _evidence_frame_uses_long_term_session(path: Any) -> bool:
    return _evidence_frame_path(path).startswith("stream/day_assets/")


def _session_image_file_available(session_id: str, rel_path: str) -> bool:
    if not _valid_session_id(session_id):
        return False
    path = Path(rel_path)
    if path.is_absolute() or any(part == ".." for part in path.parts):
        return False
    if path.suffix.lower() not in ALLOWED_SESSION_FILE_SUFFIXES:
        return False
    try:
        session_root = (ONLINE_SESSIONS_DIR / session_id).resolve()
        target_path = (ONLINE_SESSIONS_DIR / session_id / path).resolve()
        target_path.relative_to(session_root)
    except Exception:
        return False
    return target_path.exists() and target_path.is_file()


def _evidence_frame_owner_session_id(frame: dict[str, Any], requested_session_id: str, stream_context: dict[str, Any]) -> str:
    existing_owner = str(frame.get("owner_session_id") or "").strip()
    if existing_owner:
        return existing_owner
    path = frame.get("path") or frame.get("image_path")
    if _evidence_frame_uses_long_term_session(path):
        owner = str(stream_context.get("long_term_session_id") or "").strip()
        if owner:
            return owner
    return requested_session_id


def _augment_evidence_frames_for_response(
    payload: dict[str, Any],
    requested_session_id: str,
    *,
    api_base_url: str = "",
) -> dict[str, Any]:
    """Add file ownership metadata to evidence frames without changing legacy paths."""
    output = dict(payload or {})
    result = output.get("result") if isinstance(output.get("result"), dict) else None
    stream_context = {}
    if result and isinstance(result.get("stream_context"), dict):
        stream_context = result.get("stream_context") or {}
    elif isinstance(output.get("stream_context"), dict):
        stream_context = output.get("stream_context") or {}

    def augment_frames(frames: Any) -> list[dict[str, Any]]:
        augmented: list[dict[str, Any]] = []
        for frame in list(frames or []):
            if not isinstance(frame, dict):
                continue
            item = dict(frame)
            rel_path = _evidence_frame_path(item.get("path") or item.get("image_path"))
            if rel_path:
                owner_session_id = _evidence_frame_owner_session_id(item, requested_session_id, stream_context)
                item.setdefault("owner_session_id", owner_session_id)
                relative_file_url = f"/session/{owner_session_id}/file?path={quote(rel_path, safe='')}"
                display_file_url = f"{api_base_url}{relative_file_url}" if api_base_url else relative_file_url
                item["relative_file_url"] = relative_file_url
                item["file_url"] = display_file_url
                item.setdefault("image_url", display_file_url)
                item.setdefault("url", display_file_url)
                item.setdefault("src", display_file_url)
                item.setdefault("thumbnail_url", display_file_url)
                item["file_available"] = _session_image_file_available(owner_session_id, rel_path)
            augmented.append(item)
        return augmented

    if result is not None:
        result = dict(result)
        if "evidence_frames" in result:
            result["evidence_frames"] = augment_frames(result.get("evidence_frames"))
        output["result"] = result
        if "evidence_frames" in output:
            output["evidence_frames"] = augment_frames(output.get("evidence_frames"))
        elif "evidence_frames" in result:
            output["evidence_frames"] = list(result.get("evidence_frames") or [])
    elif "evidence_frames" in output:
        output["evidence_frames"] = augment_frames(output.get("evidence_frames"))
    return output


def create_online_session(
    *,
    source: str,
    original_filename: Optional[str] = None,
    metadata: Optional[dict[str, Any]] = None,
    session_id: Optional[str] = None,
) -> dict[str, Any]:
    sid = session_id or uuid4().hex[:12]
    if not _valid_session_id(sid):
        raise ValueError("invalid session_id")
    session_dir = ONLINE_SESSIONS_DIR / sid
    session_dir.mkdir(parents=True, exist_ok=False)
    payload = {
        "session_id": sid,
        "source": source,
        "original_filename": original_filename,
        "saved_video_path": str(session_dir / "input.mp4"),
        "size_bytes": 0,
        "upload_time": datetime.now(timezone.utc).isoformat(),
        "metadata": metadata or {},
    }
    write_json_atomic(session_dir / "metadata.json", payload)
    write_status(
        session_dir=session_dir,
        session_id=sid,
        status="created",
        stage=f"{source}_created",
        progress=0,
        error=None,
    )
    return {
        "session_id": sid,
        "session_dir": session_dir,
        "metadata": payload,
        "status": "created",
        "stage": f"{source}_created",
    }


def _sha256_path(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _pipeline_mode() -> str:
    mode = os.getenv("EM2MEM_PIPELINE_MODE", "mst").strip().lower()
    return mode if mode in {"mst", "legacy", "hybrid"} else "mst"


def _append_timeline_event_safe(session_dir: Path, event_type: str, **kwargs: Any) -> None:
    try:
        append_timeline_event(session_dir, event_type, **kwargs)
    except Exception as exc:
        session_id = session_dir.name if isinstance(session_dir, Path) else str(session_dir)
        print(f"[timeline] append failed session_id={session_id} event_type={event_type}: {exc}", flush=True)


def _append_qa_history_safe(
    session_id: str,
    *,
    question: str,
    answer: str = "",
    client_source: str = "unknown",
    input_method: str = "unknown",
    status: str = "done",
    error: str = "",
    task_id: str | None = None,
    response_mode: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    try:
        if not _valid_session_id(session_id):
            print(f"[qa_history] skip invalid session_id={session_id}", flush=True)
            return None
        session_dir = ONLINE_SESSIONS_DIR / session_id
        if not session_dir.exists():
            print(f"[qa_history] skip missing session_id={session_id}", flush=True)
            return None
        return append_qa_history(
            session_dir,
            session_id=session_id,
            question=question,
            answer=answer,
            client_source=client_source,
            input_method=input_method,
            status=status,
            error=error,
            task_id=task_id,
            response_mode=response_mode,
            metadata=metadata,
        )
    except Exception as exc:
        print(f"[qa_history] append failed session_id={session_id}: {exc}", flush=True)
        return None


def _admin_token_ok(x_em2mem_admin_token: str | None, authorization: str | None) -> bool:
    expected = os.getenv("EM2MEM_RUNTIME_ADMIN_TOKEN") or os.getenv("EM2MEM_API_ADMIN_TOKEN")
    if not expected:
        return False
    candidates = [x_em2mem_admin_token or ""]
    if authorization:
        candidates.append(authorization.removeprefix("Bearer ").strip())
    return any(candidate == expected for candidate in candidates)


def _inactive_session_response(session_id: str) -> JSONResponse | None:
    if not _env_bool("EM2MEM_SINGLE_ACTIVE_SESSION", False):
        return None
    try:
        from harnesses.em2mem_online.streaming.pipeline.active_session import read_active_session_id

        active_session_id = read_active_session_id(PROJECT_ROOT)
    except Exception:
        active_session_id = None
    if active_session_id and session_id != active_session_id:
        return JSONResponse(
            status_code=409,
            content={
                "status": "inactive_session",
                "message": "this session is no longer active; start a new stream or use the active session",
                "session_id": session_id,
                "active_session_id": active_session_id,
            },
        )
    return None


def _count_json(path: Path) -> int:
    return len(list(path.glob("*.json"))) if path.exists() else 0


def _record_missing_stream_chunk(session_dir: Path, chunk_index: int) -> None:
    try:
        from harnesses.em2mem_online.memory.short_term.stream_chunk_manager import StreamChunkManager, probe_duration

        manager = StreamChunkManager(session_dir)
        state = manager.load_stream_state(default={})
        if not isinstance(state, dict):
            return
        missing = set()
        for item in state.get("missing_chunks", []) or []:
            try:
                missing.add(int(item))
            except Exception:
                continue
        missing.add(int(chunk_index))
        state["missing_chunks"] = sorted(missing)
        manager.save_stream_state(state)
    except Exception:
        return


def _find_active_stream_task(
    *,
    session_id: str,
    task_type: str,
    match_fields: dict[str, Any] | None = None,
) -> tuple[str, Path, dict[str, Any]] | None:
    dirs = ensure_queue_dirs(PROJECT_ROOT)
    if task_type == "stream_asr":
        keys = ("stream_asr_queued", "stream_asr_in_progress", "stream_asr_done")
    else:
        keys = ("stream_chunk_queued", "stream_chunk_in_progress", "stream_chunk_done")
    for key in keys:
        for path in sorted(dirs[key].glob(f"{session_id}_*.json")):
            payload = read_json(path, default={})
            if not isinstance(payload, dict):
                continue
            if str(payload.get("session_id") or "") != str(session_id):
                continue
            if str(payload.get("task_type") or "") != task_type:
                continue
            matched = True
            for field, expected in (match_fields or {}).items():
                value = payload.get(field)
                try:
                    matched = int(value) == int(expected)
                except Exception:
                    matched = value == expected
                if not matched:
                    break
            if matched:
                return key, path, payload
    return None


def _find_query_task(task_id: str) -> tuple[str, Path, dict] | None:
    dirs = get_queue_dirs(PROJECT_ROOT)
    for state_key in ("query_queued", "query_in_progress", "query_done", "query_failed"):
        path = dirs[state_key] / f"{task_id}.json"
        if path.exists():
            try:
                payload = read_json(path, default=None)
            except FileNotFoundError:
                # A peer can move the task into the next state after exists.
                continue
            if payload is not None:
                return state_key, path, payload
    aborted_root = PROJECT_ROOT / "online_tasks_aborted"
    if aborted_root.exists():
        for path in sorted(aborted_root.glob(f"*/query*/{task_id}.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            payload = read_json(path, default={})
            return "query_aborted", path, payload if isinstance(payload, dict) else {}
    return None


def _memory_error_response(exc: Exception, request_id: str | None = None) -> JSONResponse:
    from harnesses.em2mem_online.memory.edit.service import MemoryEditError
    from harnesses.em2mem_online.memory.view.graph_service import MemoryGraphError
    from harnesses.em2mem_online.memory.view.service import MemoryViewError
    from harnesses.em2mem_online.memory.memory_transfer import MemoryTransferError
    if isinstance(exc, (MemoryEditError, MemoryGraphError, MemoryViewError, MemoryTransferError)):
        payload = {
            "status": "error",
            "error": {"code": exc.code, "message": exc.message, "details": getattr(exc, "details", {})},
        }
        response = JSONResponse(status_code=exc.status_code, content=payload)
    else:
        response = JSONResponse(status_code=500, content={"status": "error", "error": {"code": "memory_update_failed", "message": "长期记忆操作失败", "details": {}}})
    if request_id:
        response.headers["X-Request-ID"] = request_id
    return response


def _valid_memory_session_id(session_id: str) -> bool:
    return bool(session_id) and len(session_id) <= 200 and all(ch.isalnum() or ch in {"-", "_"} for ch in session_id)


def _video_upload_service():
    from harnesses.em2mem_online.streaming.video_upload import VideoUploadService
    return VideoUploadService(ONLINE_SESSIONS_DIR, PROJECT_ROOT)


def _memory_import_service():
    from harnesses.em2mem_online.memory.memory_transfer import MemoryImportService
    return MemoryImportService(ONLINE_SESSIONS_DIR, PROJECT_ROOT)


def _memory_export_response(session_id: str, memory_id: str, format: str, request_id: str):
    from harnesses.em2mem_online.memory.memory_transfer import MemoryTransferError, export_memory
    try:
        if format != "json":
            raise MemoryTransferError(400, "unsupported_export_format", "Only JSON export is supported.")
        result = export_memory(ONLINE_SESSIONS_DIR, session_id, memory_id)
        # Use a fixed safe filename, independent of user-controlled titles.
        filename = "memory-" + session_id + "-" + result["memory_type"] + ".json"
        return Response(content=json.dumps(result, ensure_ascii=False, allow_nan=False).encode("utf-8"),
                        media_type="application/json", headers={"X-Request-ID": request_id,
                        "Content-Disposition": f'attachment; filename="{filename}"', "Cache-Control": "no-store"})
    except Exception as exc:
        return _memory_error_response(exc, request_id)


def _compact_query_task_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Send UI fields without repeated retrieval traces; stored results stay intact."""
    common = {"status", "task_id", "session_id", "question", "created_at", "updated_at",
              "started_at", "finished_at", "progress", "queue_state", "message", "error",
              "error_type", "result_status", "response_mode", "answer", "answer_text",
              "timestamps", "latency", "generation_status", "used_memory_sources",
              "local_evidence_summary", *ANSWER_AUDIO_RESPONSE_KEYS}
    result = {key: value for key, value in payload.items() if key in common}

    def frames(value):
        return [{key: item for key, item in frame.items() if key != "frame_origins"}
                if isinstance(frame, dict) else frame for frame in value]

    if isinstance(payload.get("evidence_frames"), list):
        result["evidence_frames"] = frames(payload["evidence_frames"])
    original = payload.get("result")
    if isinstance(original, dict):
        answer = {key: value for key, value in original.items() if key in common}
        if isinstance(original.get("evidence_frames"), list):
            answer["evidence_frames"] = frames(original["evidence_frames"])
        raw = original.get("raw") or {}
        answer["raw"] = {name: {key: bool(debug.get(key)) for key in
            ["local_fallback_used", "fallback_used", "error_debug"] if key in debug}
            for name in ["llm_debug", "answer_debug"] if isinstance(debug := raw.get(name), dict)}
        result["result"] = answer
    return result
