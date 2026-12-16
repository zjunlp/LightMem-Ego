from typing import Optional
from fastapi.responses import JSONResponse
from harnesses.em2mem_online.preprocess.io_utils import read_json
from harnesses.em2mem_online.preprocess.task_queue import ensure_queue_dirs
from harnesses.em2mem_online.preprocess.task_queue import get_queue_dirs
from services.em2mem import common
from fastapi import APIRouter


router = APIRouter()


@router.on_event("startup")
def startup_prepare_task_queue() -> None:
    ensure_queue_dirs(common.PROJECT_ROOT)


@router.get("/ping")
async def ping() -> dict[str, str]:
    return {"status": "ok", "message": "Em2Mem API is running"}


@router.get("/runtime")
async def runtime_status() -> dict[str, object]:
    queue_dirs = get_queue_dirs(common.PROJECT_ROOT)
    return {
        "status": "ok",
        "mode": "upload_api_only",
        "gpu_preprocess": "external_worker",
        "queued_tasks": common._count_json(queue_dirs["queued"]),
        "in_progress_tasks": common._count_json(queue_dirs["in_progress"]),
        "queued_evidence_tasks": common._count_json(queue_dirs["evidence_queued"]),
        "in_progress_evidence_tasks": common._count_json(queue_dirs["evidence_in_progress"]),
        "queued_memory_tasks": common._count_json(queue_dirs["memory_queued"]),
        "in_progress_memory_tasks": common._count_json(queue_dirs["memory_in_progress"]),
        "queued_query_tasks": common._count_json(queue_dirs["query_queued"]),
        "in_progress_query_tasks": common._count_json(queue_dirs["query_in_progress"]),
        "queued_visual_tasks": common._count_json(queue_dirs["visual_queued"]),
        "in_progress_visual_tasks": common._count_json(queue_dirs["visual_in_progress"]),
        "queued_mst_refine_tasks": common._count_json(queue_dirs["mst_refine_queued"]),
        "in_progress_mst_refine_tasks": common._count_json(queue_dirs["mst_refine_in_progress"]),
        "queued_mst_consolidation_tasks": common._count_json(queue_dirs["mst_consolidation_queued"]),
        "in_progress_mst_consolidation_tasks": common._count_json(queue_dirs["mst_consolidation_in_progress"]),
    }


@router.get("/query_runtime")
async def query_runtime() -> dict[str, object]:
    queue_dirs = get_queue_dirs(common.PROJECT_ROOT)
    runtime_path = common.PROJECT_ROOT / "online_tasks" / "query_runtime.json"
    worker_runtime = read_json(runtime_path, default=None)
    return {
        "status": "ok",
        "default_ask_mode": common._env_str("EM2MEM_ASK_DEFAULT_MODE", "async"),
        "router": {
            "memory_router_enabled": True,
            "default_memory_mode": common._env_str("EM2MEM_DEFAULT_MEMORY_MODE", "auto"),
        },
        "loaded_sessions": (
            ((worker_runtime or {}).get("loaded_sessions"))
            or (((worker_runtime or {}).get("cache") or {}).get("loaded_sessions"))
            or []
        ),
        "worker_runtime": worker_runtime,
        "queue_counts": {
            "query_queued": common._count_json(queue_dirs["query_queued"]),
            "query_in_progress": common._count_json(queue_dirs["query_in_progress"]),
            "query_done": common._count_json(queue_dirs["query_done"]),
            "query_failed": common._count_json(queue_dirs["query_failed"]),
        },
    }


@router.get("/pipeline_runtime")
async def pipeline_runtime(session_id: Optional[str] = None) -> dict[str, object]:
    from harnesses.em2mem_online.streaming.pipeline.runtime_state import collect_pipeline_runtime

    return collect_pipeline_runtime(common.PROJECT_ROOT, common.ONLINE_SESSIONS_DIR, session_id=session_id)


@router.get("/session/{session_id}/pipeline_state")
async def session_pipeline_state(session_id: str) -> JSONResponse:
    from harnesses.em2mem_online.streaming.pipeline.runtime_state import refresh_session_pipeline_state

    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    state = refresh_session_pipeline_state(session_dir)
    return JSONResponse(status_code=200, content=state)


@router.get("/session/{session_id}/memory_versions")
async def session_memory_versions(session_id: str) -> JSONResponse:
    from harnesses.em2mem_online.memory.incremental import IncrementalMemoryAppender

    session_dir = common.ONLINE_SESSIONS_DIR / session_id
    if not session_dir.exists():
        return JSONResponse(status_code=404, content={"status": "error", "message": f"session not found: {session_id}"})
    appender = IncrementalMemoryAppender(session_id=session_id, sessions_root=common.ONLINE_SESSIONS_DIR, project_root=common.PROJECT_ROOT)
    return JSONResponse(
        status_code=200,
        content={
            "status": "ok",
            "session_id": session_id,
            "component_versions": appender.load_versions(),
            "append_state": read_json(session_dir / "em2mem" / "incremental" / "append_state.json", default={}),
            "dirty_windows": read_json(session_dir / "em2mem" / "incremental" / "dirty_windows.json", default={}),
            "graph_state": read_json(session_dir / "em2mem" / "incremental" / "graph" / "graph_state.json", default={}),
            "semantic_state": read_json(session_dir / "em2mem" / "incremental" / "semantic" / "semantic_state.json", default={}),
        },
    )
