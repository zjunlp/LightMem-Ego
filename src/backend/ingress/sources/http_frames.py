from __future__ import annotations

from typing import Any

from contracts.harness import IngestResult
from ingress.gateway import IngressGateway
from ingress.normalization import normalize_observation_payload


async def ingest_http_frame(
    gateway: IngressGateway,
    *,
    session_id: str,
    frame_bytes: bytes,
    sequence_id: int = 0,
    source_id: str = "web_camera",
    stream_id: str = "camera/ego",
    source_timestamp_ns: int | None = None,
    encoding: str = "jpeg",
    metadata: dict[str, Any] | None = None,
) -> IngestResult:
    obs = normalize_observation_payload(
        session_id=session_id,
        modality="image",
        stream_id=stream_id,
        source_id=source_id,
        sequence_id=sequence_id,
        source_timestamp_ns=source_timestamp_ns,
        encoding=encoding,
        payload_bytes=frame_bytes,
        metadata=metadata,
    )
    return await gateway.ingest(obs)
