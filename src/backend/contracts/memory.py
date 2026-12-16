from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Protocol, runtime_checkable


@dataclass
class MemoryRecord:
    memory_id: str
    session_id: str
    tier: str
    content: str
    timestamp_ns: int = field(default_factory=time.time_ns)
    stream_id: str = ""
    payload_ref: str = ""
    version: int = 1
    editable: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "memory_id": self.memory_id,
            "session_id": self.session_id,
            "tier": self.tier,
            "content": self.content,
            "timestamp_ns": self.timestamp_ns,
            "stream_id": self.stream_id,
            "payload_ref": self.payload_ref,
            "version": self.version,
            "editable": self.editable,
            "metadata": dict(self.metadata),
        }


@runtime_checkable
class MemoryProvider(Protocol):
    async def list_memories(self, *, tier: str | None = None, limit: int = 100) -> list[MemoryRecord]: ...
    async def search_memories(self, query: str, *, tier: str | None = None, limit: int = 8) -> list[MemoryRecord]: ...
    async def get_memory(self, memory_id: str) -> MemoryRecord | None: ...
    async def update_memory(self, memory_id: str, content: str, metadata: dict[str, Any] | None = None) -> MemoryRecord | None: ...
    async def delete_memory(self, memory_id: str) -> bool: ...


@runtime_checkable
class VersionedMemoryProvider(Protocol):
    async def memory_graph(self, scale: str) -> dict[str, Any]: ...
    async def revise_memory(self, body: dict[str, Any], key: str, *, rollback: bool) -> dict[str, Any]: ...
