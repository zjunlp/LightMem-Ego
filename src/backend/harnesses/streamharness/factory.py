from __future__ import annotations

from typing import Any

from contracts.capabilities import HarnessCapabilities
from .adapter import StreamHarnessAdapter


def get_streamharness_capabilities() -> HarnessCapabilities:
    return HarnessCapabilities(
        id="streamharness",
        name="StreamHarness",
        version="0.1.0",
        description="Standalone streaming proactive multimodal Agent Harness runtime (installed Python package).",
        modalities=("image", "audio", "text", "sensor"),
        supported_transports=("http_frame_audio", "file_replay", "text_events", "webrtc_whip"),
        supports_proactive=True,
        supports_tasks=True,
        supports_memory_read=True,
        supports_memory_edit=True,
        supports_memory_graph=False,
        supports_streaming_events=True,
        default_model="gpt-4o-mini",
    )


def create_streamharness_adapter(config: dict[str, Any]) -> StreamHarnessAdapter:
    return StreamHarnessAdapter(config)
