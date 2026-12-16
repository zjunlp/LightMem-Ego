from __future__ import annotations

from typing import Any, Callable

from contracts.capabilities import HarnessCapabilities
from contracts.harness import Harness

HarnessFactory = Callable[[dict[str, Any]], Harness]


class HarnessRegistry:
    """Static registry mapping harness_id -> capabilities + factory. Rejects arbitrary class paths."""

    def __init__(self) -> None:
        self._defaults: dict[str, dict[str, Any]] = {}
        self._entries: dict[str, tuple[HarnessCapabilities, HarnessFactory]] = {}

    def register(self, capabilities: HarnessCapabilities, factory: HarnessFactory, *,
                 runtime_defaults: dict[str, Any] | None = None) -> None:
        self._defaults[capabilities.id] = dict(runtime_defaults or {})
        self._entries[capabilities.id] = (capabilities, factory)

    def runtime_defaults(self, harness_id: str) -> dict[str, Any]:
        return dict(self._defaults.get(harness_id, {}))

    def get_capabilities(self, harness_id: str) -> HarnessCapabilities | None:
        entry = self._entries.get(harness_id)
        return entry[0] if entry else None

    def create(self, harness_id: str, config: dict[str, Any]) -> Harness:
        entry = self._entries.get(harness_id)
        if not entry:
            raise KeyError(f"Unknown harness_id: {harness_id!r}. Allowed: {sorted(self._entries)}")
        _, factory = entry
        return factory(config)

    def list(self) -> list[dict[str, Any]]:
        return [caps.to_dict() for caps, _ in self._entries.values()]

    def has(self, harness_id: str) -> bool:
        return harness_id in self._entries
