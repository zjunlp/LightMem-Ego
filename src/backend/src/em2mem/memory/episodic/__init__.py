"""The dense retrieval path does not require the optional HippoRAG backend."""
from importlib import import_module

__all__ = ["EpisodicMemory", "CaptionEntry"]


def __getattr__(name):
    if name not in __all__:
        raise AttributeError(name)
    return getattr(import_module(".memory", __name__), name)
