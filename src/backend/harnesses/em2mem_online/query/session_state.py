"""Resolve persisted session files, component versions and readiness reports."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from harnesses.em2mem_online.preprocess.io_utils import read_json, utc_now_iso, write_json_atomic

from .query_time import _safe_int
from .timing import _ms


def _session_path(session_dir: Path, value: str | None) -> str | None:
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return str(path)
    return str(session_dir / path)


def _session_config_path(session_dir: Path, config: dict[str, Any], key: str) -> Path | None:
    value = config.get(key)
    if not value:
        return None
    path = Path(str(value))
    return path if path.is_absolute() else session_dir / path


def _load_memory_config(session_dir: Path) -> tuple[Path, dict[str, Any]]:
    memory_config_path = session_dir / "em2mem" / "memory_config.json"
    if not memory_config_path.exists():
        raise FileNotFoundError("memory is not ready: em2mem/memory_config.json not found")
    config = read_json(memory_config_path, default={})
    if not isinstance(config, dict) or config.get("status") != "memory_ready":
        raise RuntimeError("memory is not ready")
    from harnesses.em2mem_online.memory.incremental.snapshot_manager import pin_query_snapshot
    config = pin_query_snapshot(session_dir, config)
    return memory_config_path, config


def _memory_version_from_config(config: dict[str, Any]) -> int | None:
    for key in ("latest_ready_memory_version", "memory_version", "version"):
        value = config.get(key)
        if value is None:
            continue
        try:
            parsed = int(value)
        except Exception:
            continue
        if parsed > 0:
            return parsed
    if config.get("status") == "memory_ready":
        return 1
    return None


def _status_not_ready(session_dir: Path) -> dict[str, Any]:
    status = read_json(session_dir / "status.json", default={})
    if not isinstance(status, dict):
        status = {}
    return {
        "status": "not_ready",
        "message": "memory is not ready",
        "stage": status.get("stage"),
        "progress": status.get("progress"),
    }


def _answer_memory_status_question(session_id: str, session_dir: Path, question: str, *, total_start: float = 0.0) -> dict[str, Any]:
    current_state = read_json(session_dir / "current" / "current_state.json", default={})
    frame_state = read_json(session_dir / "stream" / "frame_state.json", default={})
    mst_state = read_json(session_dir / "short_term" / "mst_state.json", default={})
    memory_config = read_json(session_dir / "em2mem" / "memory_config.json", default={})
    component_versions = read_json(session_dir / "em2mem" / "incremental" / "component_versions.json", default={})
    current_state = current_state if isinstance(current_state, dict) else {}
    frame_state = frame_state if isinstance(frame_state, dict) else {}
    mst_state = mst_state if isinstance(mst_state, dict) else {}
    memory_config = memory_config if isinstance(memory_config, dict) else {}
    component_versions = component_versions if isinstance(component_versions, dict) else {}
    summary = {
        "mcur_ready": bool(current_state.get("mcur_ready")),
        "mcur_version": current_state.get("mcur_version", 0),
        "mcur_frame_count": current_state.get("frame_count", 0),
        "frame_stream_accepted_count": frame_state.get("accepted_count", 0),
        "short_term_ready": bool(mst_state.get("short_term_ready")),
        "mst_version": mst_state.get("mst_version", 0),
        "mst_event_count": mst_state.get("event_count", 0),
        "latest_ready_memory_version": memory_config.get("latest_ready_memory_version"),
        "latest_fast_ready_version": memory_config.get("latest_fast_ready_version"),
        "latest_semantic_ready_version": memory_config.get("latest_semantic_ready_version"),
        "latest_graph_ready_version": memory_config.get("latest_graph_ready_version"),
        "long_term_full_ready": bool(memory_config.get("long_term_full_ready") or ((memory_config.get("readiness") or {}).get("long_term_full_ready") if isinstance(memory_config.get("readiness"), dict) else False)),
        "component_versions": component_versions,
    }
    answer = (
        f"Visible memory status: M_cur ready={summary['mcur_ready']} version={summary['mcur_version']} frames={summary['mcur_frame_count']}; "
        f"frame_stream accepted={summary['frame_stream_accepted_count']}; "
        f"M_st ready={summary['short_term_ready']} version={summary['mst_version']} events={summary['mst_event_count']}; "
        f"M_lt latest_ready={summary['latest_ready_memory_version']} fast={summary['latest_fast_ready_version']} "
        f"semantic={summary['latest_semantic_ready_version']} graph={summary['latest_graph_ready_version']} "
        f"full_ready={summary['long_term_full_ready']}."
    )
    return {
        "status": "ok",
        "session_id": session_id,
        "question": question,
        "query_type": "memory_status",
        "answer": answer,
        "memory_status": summary,
        "memory_completeness": "partial" if not summary["long_term_full_ready"] else "full",
        "answer_completeness": {
            "level": "partial" if not summary["long_term_full_ready"] else "complete",
            "reason": "memory_lagging" if not summary["long_term_full_ready"] else "none",
            "visible_to_user": not summary["long_term_full_ready"],
        },
        "warnings": ["long-term index may still be building; counts reflect currently visible components"] if not summary["long_term_full_ready"] else [],
        "used_memory_sources": ["runtime_state"],
        "timestamps": [],
        "evidence_frames": [],
        "retrieved_memories": [],
        "supporting_semantic_facts": [],
        "latency": {"total_ms": _ms(total_start)} if total_start else {},
        "raw": {"memory_status": summary},
    }


def _mark_active_query_component_versions(
    session_dir: Path,
    config: dict[str, Any],
    *,
    active_query_memory_version: int | None,
) -> None:
    """Record which component versions are actually loaded by query runtime.

    This is runtime metadata only. It must not build or mutate retrieval
    artifacts, but it keeps monitor/inspect output aligned with the query
    worker's loaded snapshot.
    """
    if not active_query_memory_version:
        return
    component_path = session_dir / "em2mem" / "incremental" / "component_versions.json"
    data = read_json(component_path, default={})
    if not isinstance(data, dict):
        data = {"session_id": session_dir.name}
    data["session_id"] = session_dir.name
    fast = data.setdefault("fast", {})
    if isinstance(fast, dict):
        fast.setdefault("latest_ready_version", _safe_int(config.get("latest_fast_ready_version") or active_query_memory_version, active_query_memory_version))
        fast["active_query_version"] = _safe_int(active_query_memory_version, active_query_memory_version)
    component_keys = {
        "visual": config.get("latest_visual_ready_version") or config.get("visual_version"),
        "graph": config.get("latest_graph_ready_version") or config.get("graph_version"),
        "semantic": config.get("latest_semantic_ready_version") or config.get("semantic_version"),
    }
    for key, version in component_keys.items():
        section = data.setdefault(key, {})
        if isinstance(section, dict) and version is not None:
            section["active_query_version"] = _safe_int(version, 0)
    full = data.setdefault("full", {})
    if isinstance(full, dict):
        full["active_query_version"] = _safe_int(active_query_memory_version, active_query_memory_version)
    data["active_query_memory_version"] = _safe_int(active_query_memory_version, active_query_memory_version)
    data["active_query_updated_at"] = utc_now_iso()
    data["updated_at"] = utc_now_iso()
    write_json_atomic(component_path, data)
