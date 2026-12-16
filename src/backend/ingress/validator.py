from __future__ import annotations

from contracts.source import Observation

ALLOWED_MODALITIES = {"image", "video", "audio", "text", "sensor"}
SUPPORTED_SCHEMA_VERSIONS = {"1.0"}


class ObservationValidationError(ValueError):
    pass


class ObservationValidator:
    def __init__(self, *, max_frame_bytes: int = 8 * 1024 * 1024, max_audio_bytes: int = 8 * 1024 * 1024) -> None:
        self.max_frame_bytes = max_frame_bytes
        self.max_audio_bytes = max_audio_bytes

    def validate(self, obs: Observation) -> None:
        if obs.schema_version not in SUPPORTED_SCHEMA_VERSIONS:
            raise ObservationValidationError(f"Unsupported schema_version: {obs.schema_version!r}")
        if not obs.session_id.strip():
            raise ObservationValidationError("session_id is required.")
        if not obs.source_id.strip():
            raise ObservationValidationError("source_id is required.")
        if not obs.stream_id.strip():
            raise ObservationValidationError("stream_id is required.")
        if obs.modality not in ALLOWED_MODALITIES:
            raise ObservationValidationError(f"Unsupported modality: {obs.modality!r}")
        if obs.sequence_id < 0:
            raise ObservationValidationError("sequence_id must be >= 0.")
        if obs.source_timestamp_ns < 0:
            raise ObservationValidationError("source_timestamp_ns must be >= 0.")
        if obs.modality == "text" and not (obs.payload_text or "").strip():
            raise ObservationValidationError("Non-empty text required.")
        if len(obs.payload_text or "") > 65536:
            raise ObservationValidationError("Text too long.")
        if obs.modality in ("image", "audio", "video") and not obs.payload_bytes:
            raise ObservationValidationError("Media bytes required.")
        if not obs.encoding.isascii() or not obs.encoding.replace("-", "").isalnum() or len(obs.encoding) > 20:
            raise ObservationValidationError("Invalid encoding.")
        if obs.payload_bytes is not None:
            limit = self.max_audio_bytes if obs.modality == "audio" else self.max_frame_bytes
            if len(obs.payload_bytes) > limit:
                raise ObservationValidationError(
                    f"Payload size {len(obs.payload_bytes)} exceeds limit {limit} bytes for {obs.modality}."
                )
