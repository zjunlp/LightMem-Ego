"""Public cockpit replay. A private deployment can install its own entry point instead."""
from dataclasses import replace

from harnesses.streamharness import StreamHarnessAdapter, get_streamharness_capabilities


def capabilities(base=None):
    base = base or get_streamharness_capabilities()
    return replace(
        base, id="streamharness_auto", name="StreamHarness-Auto",
        description="Simulated vehicle events and synchronized replay using StreamHarness.",
        supported_transports=("http_frame_audio",),
        modalities=("image", "text"),
        metadata={**base.metadata, "simulation": True, "default_source": "cockpit",
                  "features": ["multi_camera_replay", "simulated_vehicle_state"]},
    )


class CockpitReplay(StreamHarnessAdapter):
    def capabilities(self):
        return capabilities(super().capabilities())

    def runtime_snapshot(self):
        return {**super().runtime_snapshot(), "capabilities": self.capabilities().to_dict()}
