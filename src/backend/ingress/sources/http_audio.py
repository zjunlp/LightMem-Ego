from __future__ import annotations

from typing import Any

from contracts.harness import IngestResult
from ingress.gateway import IngressGateway
from ingress.normalization import normalize_observation_payload


async def ingest_http_audio(
    gateway: IngressGateway,
    *,
    session_id: str,
    audio_bytes: bytes,
    sequence_id: int = 0,
    source_id: str = "web_microphone",
    stream_id: str = "audio/microphone",
    source_timestamp_ns: int | None = None,
    duration_ns: int | None = None,
    encoding: str = "wav",
    metadata: dict[str, Any] | None = None,
) -> IngestResult:
    obs = normalize_observation_payload(
        session_id=session_id,
        modality="audio",
        stream_id=stream_id,
        source_id=source_id,
        sequence_id=sequence_id,
        source_timestamp_ns=source_timestamp_ns,
        duration_ns=duration_ns,
        encoding=encoding,
        payload_bytes=audio_bytes,
        metadata=metadata,
    )
    return await gateway.ingest(obs)
