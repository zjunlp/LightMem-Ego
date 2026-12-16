import asyncio
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from fastapi import FastAPI
from fastapi import Request as FastAPIRequest
from fastapi.middleware.cors import CORSMiddleware

from settings import cors_origins as _cors_origins
from harnesses.em2mem_online.preprocess.io_utils import read_json
from harnesses.em2mem_online.preprocess.text_normalization import simplify_chinese_text
from harnesses.em2mem_online.preprocess.task_queue import enqueue_stream_asr_task, get_queue_dirs
from services.em2mem import common

app = FastAPI(title="Em2Mem Upload API")


def _is_voice_question_timing_path(method: str, path: str) -> bool:
    if method.upper() != "POST":
        return False
    return path.endswith("/audio_question") or path.endswith("/audio_question/stream")


@app.middleware("http")
async def _voice_question_timing_middleware(request: FastAPIRequest, call_next):
    path = request.url.path
    if not _is_voice_question_timing_path(request.method, path):
        return await call_next(request)

    request_id = uuid4().hex[:8]
    started_at = time.perf_counter()
    request.state.vq_timing_id = request_id
    request.state.vq_timing_start = started_at
    client = request.client.host if request.client else ""
    common._vq_timing_log("request_received", request_id=request_id, path=path, client=client)
    status_code: int | None = None
    error: str | None = None
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    except Exception as exc:
        error = str(exc)
        raise
    finally:
        common._vq_timing_log(
            "response_sent",
            request_id=request_id,
            path=path,
            status_code=status_code,
            total_ms=common._vq_timing_ms(started_at),
            error=error,
        )


EM2MEM_CORS_ORIGINS = _cors_origins()


app.add_middleware(
    CORSMiddleware,
    allow_origins=EM2MEM_CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["ETag", "X-Request-ID", "Content-Disposition"],
)


def _register_optional_demo_routes() -> None:
    if not common._env_bool("EM2MEM_ENABLE_DEMO_ROUTES", True):
        return
    try:
        import demo.api  # noqa: F401
    except ModuleNotFoundError as exc:
        if str(exc.name or "") != "demo":
            print(f"[demo] optional demo routes not registered: {exc}", flush=True)
    except RuntimeError as exc:
        if "already registered" not in str(exc):
            print(f"[demo] optional demo routes failed to register: {exc}", flush=True)
    except Exception as exc:
        print(f"[demo] optional demo routes failed to register: {exc}", flush=True)


_register_optional_demo_routes()
