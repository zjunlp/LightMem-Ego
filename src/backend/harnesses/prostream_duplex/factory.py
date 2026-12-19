"""Opt-in runtime components. No speech or CUDA imports during discovery."""

from contracts.capabilities import ModelDescriptor

from .adapter import MODEL, ProStreamDuplex, capabilities
from .engine import LocalEngine


def build_duplex(voice_dir):
    engine = LocalEngine()

    def factory(config):
        if voice_dir:
            from .voice import DuplexVoice

            return ProStreamDuplex(config, engine, lambda harness: DuplexVoice(harness, voice_dir))
        return ProStreamDuplex(config, engine)

    return capabilities(bool(voice_dir)), factory


def backbone():
    return ModelDescriptor(
        id=MODEL,
        name="ProStream V4.3 · step564",
        provider="prostream",
        modalities=("image", "text"),
        native_streaming=True,
        proactive=True,
        interruptible=True,
        full_duplex=True,
        max_images_per_call=4,
        api_key_env="",
        endpoint_env="",
        description="Local Qwen3-VL-8B with V4.3 step564. Optional CPU speech in the harness.",
        metadata={"revision": MODEL, "local": True},
    )
