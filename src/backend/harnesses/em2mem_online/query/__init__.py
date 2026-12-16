"""Resolve public entry points lazily so lightweight stores can import cache schemas."""
from importlib import import_module

_EXPORTS = {
    "GLOBAL_SESSION_ENGINE_CACHE": ".query_cache",
    "SessionEngineCache": ".query_cache",
    "InteractionCache": ".interaction_cache",
    "LoadedQueryEngine": ".query_engine",
    "load_query_engine": ".query_engine",
    "query_session": ".query_engine",
}
__all__ = list(_EXPORTS)


def __getattr__(name):
    if name not in _EXPORTS:
        raise AttributeError(name)
    return getattr(import_module(_EXPORTS[name], __name__), name)
