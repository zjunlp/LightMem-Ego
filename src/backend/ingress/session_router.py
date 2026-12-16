from __future__ import annotations

from contracts.harness import Harness


class SessionRouter:
    """O(1) hot-path router from session_id to its bound Harness adapter (no registry lookups per frame)."""

    def __init__(self) -> None:
        self._routes: dict[str, Harness] = {}

    def bind(self, session_id: str, harness: Harness) -> None:
        self._routes[session_id] = harness

    def unbind(self, session_id: str) -> None:
        self._routes.pop(session_id, None)

    def resolve(self, session_id: str) -> Harness | None:
        return self._routes.get(session_id)

    def active_session_ids(self) -> list[str]:
        return list(self._routes.keys())
