from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any


@dataclass
class Observation:
    session_id: str
    source_id: str
    stream_id: str
    modality: str
    sequence_id: int
    source_timestamp_ns: int
    arrival_timestamp_ns: int = field(default_factory=time.time_ns)
    clock_id: str = "device_monotonic"
    encoding: str = "raw"
    payload_ref: str = ""
    payload_bytes: bytes | None = None
    payload_text: str | None = None
    duration_ns: int | None = None
    schema_version: str = "1.0"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_wire_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "session_id": self.session_id,
            "source_id": self.source_id,
            "stream_id": self.stream_id,
            "modality": self.modality,
            "sequence_id": self.sequence_id,
            "source_timestamp_ns": self.source_timestamp_ns,
            "arrival_timestamp_ns": self.arrival_timestamp_ns,
            "clock_id": self.clock_id,
            "encoding": self.encoding,
            "payload_ref": self.payload_ref,
            "payload_text": self.payload_text,
            "duration_ns": self.duration_ns,
            "metadata": dict(self.metadata),
        }


@dataclass
class CaptureProfile:
    target_fps: float = 1.0
    resolution: tuple[int, int] = (1280, 720)
    image_encoding: str = "jpeg"
    image_quality: int = 80
    audio_enabled: bool = True
    audio_sample_rate: int = 16000
    transport_mode: str = "http_frame_audio"

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_fps": self.target_fps,
            "resolution": list(self.resolution),
            "image_encoding": self.image_encoding,
            "image_quality": self.image_quality,
            "audio_enabled": self.audio_enabled,
            "audio_sample_rate": self.audio_sample_rate,
            "transport_mode": self.transport_mode,
        }
