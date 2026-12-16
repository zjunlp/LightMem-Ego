from __future__ import annotations

import time
from typing import Any

from contracts.source import Observation


def normalize_observation_payload(
    *,
    session_id: str,
    modality: str,
    stream_id: str | None = None,
    source_id: str = "web_client",
    sequence_id: int = 0,
    source_timestamp_ns: int | None = None,
    clock_id: str = "device_monotonic",
    encoding: str = "raw",
    payload_ref: str = "",
    payload_bytes: bytes | None = None,
    payload_text: str | None = None,
    duration_ns: int | None = None,
    schema_version: str = "1.0",
    metadata: dict[str, Any] | None = None,
) -> Observation:
    arrival_ns = time.time_ns()
    default_stream = {
        "image": "camera/ego",
        "video": "camera/ego",
        "audio": "audio/microphone",
        "text": "text/user",
        "sensor": "sensor/default",
    }.get(modality, "stream/default")
    return Observation(
        schema_version=schema_version,
        session_id=session_id,
        source_id=source_id,
        stream_id=stream_id or default_stream,
        modality=modality,
        sequence_id=sequence_id,
        source_timestamp_ns=source_timestamp_ns if source_timestamp_ns is not None else arrival_ns,
        arrival_timestamp_ns=arrival_ns,
        clock_id=clock_id,
        encoding=encoding,
        payload_ref=payload_ref,
        payload_bytes=payload_bytes,
        payload_text=payload_text,
        duration_ns=duration_ns,
        metadata=dict(metadata or {}),
    )
