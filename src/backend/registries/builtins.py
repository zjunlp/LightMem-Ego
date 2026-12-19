"""The only platform module that imports built-in harness adapters."""
from dataclasses import replace
from importlib.util import find_spec

from harnesses.api_stream import ApiStreamHarness
from harnesses.api_stream import capabilities as api_capabilities
from harnesses.em2mem_online.adapter import create_em2mem_adapter, get_em2mem_capabilities
from registries.plugins import register_plugins
from registries.harness_registry import HarnessRegistry
from settings import PlatformSettings


def build_harness_registry(settings: PlatformSettings) -> HarnessRegistry:
    harness_registry = HarnessRegistry()
    catalog = settings.load_yaml_dir("harnesses")

    def register(descriptor, factory):
        # YAML can tune display metadata and defaults, never grant capabilities.
        config = catalog.get(descriptor.id, {})
        overrides = {key: config[key] for key in ("name", "description", "default_model") if key in config}
        harness_registry.register(replace(descriptor, **overrides), factory,
                                  runtime_defaults=config.get("runtime_defaults"))

    register(get_em2mem_capabilities(), create_em2mem_adapter)
    if find_spec("streamharness") is not None:
        from harnesses.streamharness import create_streamharness_adapter, get_streamharness_capabilities
        register(get_streamharness_capabilities(), create_streamharness_adapter)

        if settings.auto_simulation:
            from harnesses.streamharness_auto import CockpitReplay, capabilities
            harness_registry.register(capabilities(), CockpitReplay)

    if settings.enable_chat_api:
        from harnesses.api_stream import WindowedChat
        harness_registry.register(WindowedChat.descriptor(), WindowedChat)
    if settings.enable_prostream:
        from harnesses.prostream_duplex.factory import build_duplex
        register(*build_duplex(settings.prostream_voice_dir))
    register(api_capabilities(), ApiStreamHarness)
    register_plugins(harness_registry, settings.harness_plugins)
    return harness_registry


def register_duplex_catalog(models, sources):
    from harnesses.prostream_duplex.factory import backbone
    from registries.source_registry import TransportDescriptor

    models.register(backbone())
    sources.register_transport(TransportDescriptor(
        "duplex_ws", "Duplex WebSocket", ("image", "audio", "text"),
        "Live camera, PCM16 and interruptible turns on one connection."), device="browser")
