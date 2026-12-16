from __future__ import annotations

from typing import Any

from contracts.memory import MemoryProvider
from services.harness_service import HarnessService


class MemoryService:
    """Capability-driven memory access delegating to Harness MemoryProvider."""

    def __init__(self, harness_service: HarnessService) -> None:
        self.harness_service = harness_service

    def _require_provider(self, session_id: str) -> MemoryProvider:
        harness = self.harness_service.get(session_id)
        if harness is None:
            raise KeyError(f"Active session '{session_id}' not found.")
        if not isinstance(harness, MemoryProvider):
            raise NotImplementedError(f"Harness '{harness.capabilities().id}' does not implement MemoryProvider.")
        return harness

    async def list_memories(self, session_id: str, *, tier: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        provider = self._require_provider(session_id)
        return [rec.to_dict() for rec in await provider.list_memories(tier=tier, limit=limit)]

    async def search_memories(self, session_id: str, query: str, *, tier: str | None = None, limit: int = 8) -> list[dict[str, Any]]:
        provider = self._require_provider(session_id)
        return [rec.to_dict() for rec in await provider.search_memories(query, tier=tier, limit=limit)]

    async def get_memory(self, session_id: str, memory_id: str) -> dict[str, Any] | None:
        provider = self._require_provider(session_id)
        rec = await provider.get_memory(memory_id)
        return rec.to_dict() if rec else None

    async def update_memory(
        self,
        session_id: str,
        memory_id: str,
        content: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        provider = self._require_provider(session_id)
        rec = await provider.update_memory(memory_id, content, metadata=metadata)
        return rec.to_dict() if rec else None

    async def delete_memory(self, session_id: str, memory_id: str) -> bool:
        provider = self._require_provider(session_id)
        return await provider.delete_memory(memory_id)

    def versioned(self, session_id: str):
        from contracts.errors import HarnessError
        from contracts.memory import VersionedMemoryProvider

        provider = self.harness_service.get(session_id)
        if provider is None:
            raise HarnessError("Active session not found.", 404)
        if not isinstance(provider, VersionedMemoryProvider):
            raise HarnessError("This harness does not support versioned memory.", 501)
        return provider
