"""Time codes, frame metadata and the device clock for a query."""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from harnesses.em2mem_online.memory.time import keyframe_path_seconds, seconds_value
from harnesses.em2mem_online.preprocess.io_utils import read_json


def _hhmmssff_to_seconds(value: str | float | int) -> float:
    if isinstance(value, (float, int)):
        return float(value)
    text = str(value).strip().zfill(8)
    try:
        hours = int(text[0:2])
        minutes = int(text[2:4])
        seconds = int(text[4:6])
        frames = int(text[6:8])
    except ValueError:
        return 0.0
    return hours * 3600 + minutes * 60 + seconds + frames / 100.0


def _event_timestamps(event: dict[str, Any]) -> dict[str, float]:
    return {
        "start": _hhmmssff_to_seconds(event.get("start_time", "0")),
        "end": _hhmmssff_to_seconds(event.get("end_time", "0")),
    }


def _keyframe_timestamp(path: str, evidence_frame: dict[str, Any] | None = None) -> float | None:
    if evidence_frame and evidence_frame.get("timestamp") is not None:
        timestamp = _normalize_keyframe_timestamp(evidence_frame["timestamp"], path)
        if timestamp is not None:
            return timestamp
    return keyframe_path_seconds(path)


def _normalize_keyframe_timestamp(value: Any, path: str | None = None, token: str | None = None) -> float | None:
    """Metadata is seconds; a supplied filename token explicitly encodes its unit."""
    timestamp = seconds_value(value)
    if timestamp is None:
        return None
    if token is not None and len(token) >= 7:
        timestamp /= 1000.0
    return round(timestamp, 3)


def _normalize_frame_timestamps_in_context(value: Any) -> Any:
    if isinstance(value, dict):
        item = dict(value)
        if "timestamp" in item:
            path = str(item.get("path") or item.get("image_path") or "")
            item["timestamp"] = _normalize_keyframe_timestamp(item.get("timestamp"), path)
        for key in ("referenced_evidence_frames", "evidence_frames", "keyframes"):
            if key in item:
                item[key] = _normalize_frame_timestamps_in_context(item[key])
        return item
    if isinstance(value, list):
        return [_normalize_frame_timestamps_in_context(item) for item in value]
    return value


def _canonical_segment_id(value: Any) -> str:
    text = str(value or "")
    match = re.search(r"(seg_\d{6}_\d{6})(?:_\d{4})?", text)
    if match:
        return match.group(1)
    parts = text.split("_")
    if len(parts) == 5 and parts[0] == "seg" and all(p.isdigit() for p in parts[1:]):
        return "_".join(parts[:4])
    return text


def _safe_float(value: Any, default: float = 0.0) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _safe_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _seconds_to_hhmmssff(seconds: float, fps_for_code: int = 100) -> str:
    total_frames = max(0, int(round(float(seconds or 0.0) * fps_for_code)))
    total_seconds, frames = divmod(total_frames, fps_for_code)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}{minutes:02d}{secs:02d}{frames:02d}"


def _latest_rokid_relative_seconds(session_dir: Path) -> float:
    candidates: list[float] = []
    for rel_path, keys in (
        (Path("stream") / "frame_state.json", ("latest_memory_relative_ts_ms", "latest_relative_ts_ms")),
        (Path("stream") / "audio_state.json", ("latest_relative_ts_ms",)),
        (Path("stream") / "rokid_state.json", ("latest_frame_relative_ts_ms", "latest_audio_relative_ts_ms")),
    ):
        payload = read_json(session_dir / rel_path, default={})
        if not isinstance(payload, dict):
            continue
        for key in keys:
            if payload.get(key) is not None:
                candidates.append(max(0.0, _safe_float(payload.get(key), 0.0) / 1000.0))
    current_state = read_json(session_dir / "current" / "current_state.json", default={})
    if isinstance(current_state, dict):
        for key in ("current_time", "window_end_time"):
            if current_state.get(key) is not None:
                candidates.append(max(0.0, _safe_float(current_state.get(key), 0.0)))
    return max(candidates) if candidates else 0.0


def _rokid_query_time_override(day_context: dict[str, Any] | None, runtime_session_dir: Path) -> dict[str, Any] | None:
    if not isinstance(day_context, dict):
        return None
    day_label = str(day_context.get("day_label") or "").strip()
    if not day_label:
        return None
    display_day_label = str(day_context.get("display_day_label") or day_label).strip()
    relative_seconds = _latest_rokid_relative_seconds(runtime_session_dir)
    relative_base_seconds = max(0.0, _safe_float(day_context.get("relative_ts_base_ms"), 0.0) / 1000.0)
    local_seconds = max(0.0, relative_seconds - relative_base_seconds)
    return {
        "until_date": day_label,
        "until_time": _seconds_to_hhmmssff(local_seconds),
        "relative_seconds": round(relative_seconds, 3),
        "local_day_seconds": round(local_seconds, 3),
        "day_label": day_context.get("day_label"),
        "weekday_label": day_context.get("weekday_label"),
        "display_day_label": display_day_label,
    }
