from __future__ import annotations

from math import ceil, floor
from pathlib import Path
from typing import Any

from config_values import env_bool

from harnesses.em2mem_online.preprocess.io_utils import utc_now_iso, write_json_atomic
from harnesses.em2mem_online.memory.short_term.mst_store import MSTStore


def _window_id(start: float, end: float) -> str:
    return f"win_{int(start):06d}_{int(end):06d}"


def build_refined_ready_windows(store: MSTStore, window_seconds: float = 30.0, *,
                                events=None, seal_tail=False) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if window_seconds <= 0:
        raise ValueError("window_seconds must be positive")
    if events is None:
        events = store._snapshot(archive=True).rows
    state = store.get_state()
    last_processed = float(state.get("last_processed_time", 0.0) or 0.0)
    if not events:
        payload: list[dict[str, Any]] = []
        summary = {
            "session_id": store.session_id,
            "total_event_count": 0,
            "refined_event_count": 0,
            "pending_event_count": 0,
            "ready_30s_window_count": 0,
            "not_ready_30s_window_count": 0,
            "updated_at": utc_now_iso(),
        }
        return payload, summary

    max_end = max(float(event.get("end_time", 0.0)) for event in events)
    last_processed = max(last_processed, max_end)
    if env_bool("EM2MEM_ALIGN_EPISODE_WINDOWS", False):
        seal_tail = seal_tail or any(
            event.get("boundary_reason") == "stream_end" and float(event["end_time"]) == max_end
            for event in events
        )

    # Index only occupied half-open intervals. A spanning event belongs to
    # each touched window, in archive order, even with a sparse timeline.
    buckets: dict[int, list[dict[str, Any]]] = {}
    for event in events:
        lo = float(event.get("start_time", 0.0))
        hi = float(event.get("end_time", 0.0))
        for index in range(max(0, floor(lo / window_seconds)), ceil(hi / window_seconds)):
            buckets.setdefault(index, []).append(event)
    windows = []
    for index in sorted(buckets):
        start = index * window_seconds
        end = start + window_seconds
        window_events = buckets[index]
        if seal_tail and start < max_end < end:
            end = max_end
        refined = [
            event
            for event in window_events
            if event.get("status") in {"refined", "final"}
            and not event.get("needs_refine")
            and not event.get("refined_stale")
        ]
        failed = [event for event in window_events if event.get("status") == "refine_failed"]
        provisional = [
            event
            for event in window_events
            if event.get("status") not in {"refined", "final", "refine_failed"}
            or event.get("needs_refine")
            or event.get("refined_stale")
        ]
        closed = end <= last_processed + 1e-6
        ready = bool(closed and len(refined) == len(window_events) and window_events)
        windows.append(
            {
                "window_id": _window_id(start, end),
                "start_time": round(start, 3),
                "end_time": round(end, 3),
                "event_ids": [event.get("event_id") for event in window_events],
                "event_count": len(window_events),
                "refined_event_count": len(refined),
                "provisional_event_count": len(provisional),
                "refine_failed_event_count": len(failed),
                "is_refined_ready": ready,
                "is_closed_window": closed,
                "ready_for_30s_episodic": ready,
            }
        )

    refined_count = sum(
        1
        for event in events
        if event.get("status") in {"refined", "final"}
        and not event.get("needs_refine")
        and not event.get("refined_stale")
    )
    ready_count = sum(1 for window in windows if window.get("ready_for_30s_episodic"))
    summary = {
        "session_id": store.session_id,
        "total_event_count": len(events),
        "refined_event_count": refined_count,
        "pending_event_count": len(events) - refined_count,
        "ready_30s_window_count": ready_count,
        "not_ready_30s_window_count": len(windows) - ready_count,
        "updated_at": utc_now_iso(),
    }
    return windows, summary


def refresh_refine_windows(store: MSTStore, *, events=None, seal_tail=False):
    windows, summary = build_refined_ready_windows(store, events=events, seal_tail=seal_tail)
    store.refine_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(store.ready_windows_path, windows)
    write_json_atomic(store.refine_state_path, summary)
    return windows


def write_refine_status(store: MSTStore) -> tuple[Path, Path]:
    refresh_refine_windows(store)
    return store.ready_windows_path, store.refine_state_path
