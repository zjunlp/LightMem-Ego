from __future__ import annotations

from streamharness import Observation as RuntimeObservation
from contracts.source import Observation as AppObservation


def map_observation(obs: AppObservation) -> RuntimeObservation:
    return RuntimeObservation(
        session_id=obs.session_id,
        source_id=obs.source_id,
        stream_id=obs.stream_id,
        modality=obs.modality,
        sequence_id=obs.sequence_id,
        source_timestamp_ns=obs.source_timestamp_ns,
        arrival_timestamp_ns=obs.arrival_timestamp_ns,
        clock_id=obs.clock_id,
        encoding=obs.encoding,
        payload_ref=obs.payload_ref,
        payload_bytes=obs.payload_bytes,
        payload_text=obs.payload_text,
        duration_ns=obs.duration_ns,
        schema_version=obs.schema_version,
        metadata=dict(obs.metadata),
    )
