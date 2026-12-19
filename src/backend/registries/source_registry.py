from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class TransportDescriptor:
    id: str
    name: str
    modalities: tuple[str, ...]
    description: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "modalities": list(self.modalities),
            "description": self.description,
            "metadata": dict(self.metadata),
        }


class SourceRegistry:
    """Registry of supported ingress transports and device templates."""

    def __init__(self) -> None:
        self._transports: dict[str, TransportDescriptor] = {}
        self._devices: dict[str, dict[str, Any]] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        defaults = [
            TransportDescriptor("http_frame_audio", "HTTP Frame + Audio", ("image", "audio", "text"), "Recommended stable JPEG/WebP + PCM/WAV HTTP ingest."),
            TransportDescriptor("video_chunks", "HTTP Video Chunks", ("video", "audio", "text"), "Fallback chunked video upload stream."),
            TransportDescriptor("webrtc_whip", "WebRTC / WHIP", ("video", "audio"), "Low-latency continuous media via SRS WHIP."),
            TransportDescriptor("rtmp", "RTMP Live Ingest", ("video", "audio"), "Live RTMP stream pull via SRS."),
            TransportDescriptor("file_replay", "File / Video Replay", ("video", "image", "audio", "text"), "Deterministic file replay or full video upload."),
            TransportDescriptor("text_events", "Text & Sensor Events", ("text", "sensor"), "Lightweight structured text or sensor observation stream."),
        ]
        for desc in defaults:
            self.register_transport(desc)

    def register_transport(self, descriptor: TransportDescriptor, *, device: str = "") -> None:
        self._transports[descriptor.id] = descriptor
        if device and device in self._devices:
            transports = self._devices[device].setdefault("supported_transports", [])
            if descriptor.id not in transports:
                transports.append(descriptor.id)

    def load_devices(self, devices: dict[str, dict[str, Any]]) -> None:
        self._devices.update(devices)

    def get_transport(self, transport_id: str) -> TransportDescriptor | None:
        return self._transports.get(transport_id)

    def list_transports(self) -> list[dict[str, Any]]:
        return [t.to_dict() for t in self._transports.values()]

    def get_device_template(self, device_type: str) -> dict[str, Any] | None:
        return self._devices.get(device_type)

    def list_device_templates(self) -> list[dict[str, Any]]:
        return list(self._devices.values())
