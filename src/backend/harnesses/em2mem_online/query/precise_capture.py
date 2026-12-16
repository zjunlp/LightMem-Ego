"""Recover accepted captures near explicit time points in sparse video events."""
import json
import re

from ..memory.time import seconds_value
from ..reasoning.query_constraints import overlaps
from ..retrieval.evidence_content import action_window, content_fields, _missing_visual_intervals


def accepted_frames(directory):
    """Read the local ingestion manifest, never infer frame numbers from FPS."""
    try:
        with (directory / "stream/frame_events.jsonl").open() as stream:
            for line in stream:
                if '"frame_received"' not in line:
                    continue
                try:
                    record = json.loads(line)
                except ValueError:
                    continue
                if (not isinstance(record, dict) or record.get("session_id") != directory.name
                        or record.get("event_type") != "frame_received"):
                    continue
                meta = record.get("metadata")
                if not isinstance(meta, dict) or meta.get("memory_accepted") is not True:
                    continue
                path = meta.get("saved_path")
                ms = record.get("relative_ts_ms")
                if (isinstance(ms, int) and isinstance(path, str)
                        and re.fullmatch(r"stream/frames/frame_[0-9]+\.jpg", path)):
                    yield ms / 1000, path
    except (OSError, UnicodeError):
        return


def add_precise_captures(directory, events, points):
    """Supplement a distant keyframe only within a covered, selected action."""
    wanted = {}
    for event in events:
        if event.get("source_memory") != "M_lt":
            continue
        frames = event["evidence_frames"]
        fields = {**content_fields(event), "caption": event.get("caption")}
        for point in points:
            point = seconds_value(point)
            if point is None:
                continue
            span = [point, point]
            if not overlaps(*action_window(event), span) or _missing_visual_intervals(event, fields, [span]):
                continue
            if not any(isinstance(a, dict) and overlaps(*action_window(a), span)
                       for a in fields.get("main_actions", ())):
                continue
            offsets = [abs(point - ts) for f in frames if (ts := seconds_value(f.get("timestamp"))) is not None
                       and f["path"].startswith("stream/frames/")]
            if offsets and 1 <= min(offsets) <= 2:
                wanted[point] = frames
    if not wanted:
        return
    for ts, path in accepted_frames(directory):
        if ts not in wanted:
            continue
        file = directory / path
        if file.is_file() and file.resolve().is_relative_to(directory.resolve()):
            wanted.pop(ts).append(dict(path=path, timestamp=ts, capture_time_origin="frame_received"))
        if not wanted:
            return
