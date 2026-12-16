from __future__ import annotations

from typing import Any

from contracts.harness import IngestResult
from ingress.gateway import IngressGateway
from ingress.normalization import normalize_observation_payload


async def ingest_text_event(
    gateway: IngressGateway,
    *,
    session_id: str,
    text: str,
    sequence_id: int = 0,
    source_id: str = "user_input",
    stream_id: str = "text/user",
    source_timestamp_ns: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> IngestResult:
    obs = normalize_observation_payload(
        session_id=session_id,
        modality="text",
        stream_id=stream_id,
        source_id=source_id,
        sequence_id=sequence_id,
        source_timestamp_ns=source_timestamp_ns,
        encoding="utf-8",
        payload_text=text,
        metadata=metadata,
    )
    return await gateway.ingest(obs, persist_media=False)
