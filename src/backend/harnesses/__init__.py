"""Lazy exports keep optional runtime dependencies outside the core import path."""
from importlib import import_module

__all__ = ["EM2MemOnlineAdapter", "StreamHarnessAdapter", "create_em2mem_adapter",
           "create_streamharness_adapter", "get_em2mem_capabilities", "get_streamharness_capabilities",
           "ApiStreamHarness"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    module = "api_stream" if name == "ApiStreamHarness" else (
        "streamharness" if "streamharness" in name.lower() else "em2mem_online")
    return getattr(import_module(f".{module}", __name__), name)
