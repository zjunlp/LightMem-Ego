"""Expose stores without importing retrieval while query constraints initialize."""
from importlib import import_module

_STORES = {"MCurStore": ".current.mcur_store", "MSTStore": ".short_term.mst_store"}
__all__ = list(_STORES)


def __getattr__(name):
    if name not in _STORES:
        raise AttributeError(name)
    return getattr(import_module(_STORES[name], __name__), name)
