from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Any, Protocol, runtime_checkable


@dataclass
class TaskRecord:
    task_id: str
    session_id: str
    title: str
    instruction: str
    trigger_keywords: list[str] = field(default_factory=list)
    status: str = "active"
    created_at_ns: int = field(default_factory=time.time_ns)
    updated_at_ns: int = field(default_factory=time.time_ns)
    expires_at_ns: int | None = None
    trigger_count: int = 0
    last_triggered_ns: int | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "session_id": self.session_id,
            "title": self.title,
            "instruction": self.instruction,
            "trigger_keywords": list(self.trigger_keywords),
            "status": self.status,
            "created_at_ns": self.created_at_ns,
            "updated_at_ns": self.updated_at_ns,
            "expires_at_ns": self.expires_at_ns,
            "trigger_count": self.trigger_count,
            "last_triggered_ns": self.last_triggered_ns,
            "metadata": dict(self.metadata),
        }


@runtime_checkable
class TaskProvider(Protocol):
    async def create_task(
        self,
        title: str,
        instruction: str,
        *,
        trigger_keywords: list[str] | None = None,
        expires_at_ns: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> TaskRecord: ...
    async def cancel_task(self, task_id: str) -> TaskRecord | None: ...
    async def list_tasks(self, *, active_only: bool = False) -> list[TaskRecord]: ...
