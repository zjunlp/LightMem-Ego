"""Built-in EM²Mem Online implementation with lazily loaded runtime and factory."""
from importlib import import_module

__all__ = ["EM2MemOnlineRuntime", "EM2MemOnlineAdapter", "create_em2mem_adapter", "get_em2mem_capabilities"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    return getattr(import_module(".adapter", __name__), name)
