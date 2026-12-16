from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class HarnessCapabilities:
    id: str
    name: str
    version: str
    description: str = ""
    modalities: tuple[str, ...] = ("text", "image")
    supported_transports: tuple[str, ...] = ("http_frame_audio", "text_events")
    supports_proactive: bool = False
    supports_tasks: bool = False
    supports_memory_read: bool = True
    supports_memory_edit: bool = False
    supports_memory_graph: bool = False
    supports_streaming_events: bool = True
    default_model: str = "gpt-4o-mini"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "version": self.version,
            "description": self.description,
            "modalities": list(self.modalities),
            "supported_transports": list(self.supported_transports),
            "supports_proactive": self.supports_proactive,
            "supports_tasks": self.supports_tasks,
            "supports_memory_read": self.supports_memory_read,
            "supports_memory_edit": self.supports_memory_edit,
            "supports_memory_graph": self.supports_memory_graph,
            "supports_streaming_events": self.supports_streaming_events,
            "default_model": self.default_model,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class ModelDescriptor:
    id: str
    name: str
    provider: str
    modalities: tuple[str, ...] = ("text", "image")
    native_streaming: bool = False
    proactive: bool = False
    interruptible: bool = True
    full_duplex: bool = False
    max_images_per_call: int = 8
    endpoint_env: str = "OPENAI_BASE_URL"
    api_key_env: str = "OPENAI_API_KEY"
    description: str = ""
    available: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "provider": self.provider,
            "modalities": list(self.modalities),
            "native_streaming": self.native_streaming,
            "proactive": self.proactive,
            "interruptible": self.interruptible,
            "full_duplex": self.full_duplex,
            "max_images_per_call": self.max_images_per_call,
            "description": self.description,
            "available": self.available,
            "metadata": dict(self.metadata),
        }
