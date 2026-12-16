from __future__ import annotations

from contracts.harness import Harness


class SessionRouter:
    """O(1) hot-path router from session_id to its bound Harness adapter (no registry lookups per frame)."""

    def __init__(self) -> None:
        self._modalities = {}
        self._routes: dict[str, Harness] = {}

    def bind(self, session_id: str, harness: Harness, modalities=None) -> None:
        supported = set(harness.capabilities().modalities)
        self._modalities[session_id] = supported.intersection(modalities or supported)
        self._routes[session_id] = harness

    def unbind(self, session_id: str) -> None:
        self._routes.pop(session_id, None)
        self._modalities.pop(session_id, None)

    def accepts(self, session_id, modality):
        return modality in self._modalities.get(session_id, ())

    def resolve(self, session_id: str) -> Harness | None:
        return self._routes.get(session_id)

    def active_session_ids(self) -> list[str]:
        return list(self._routes.keys())
