from __future__ import annotations

from typing import Any

from contracts.tasks import TaskProvider
from services.harness_service import HarnessService


class TaskService:
    """Capability-driven task management delegating to Harness TaskProvider."""

    def __init__(self, harness_service: HarnessService) -> None:
        self.harness_service = harness_service

    def _require_provider(self, session_id: str) -> TaskProvider:
        harness = self.harness_service.get(session_id)
        if harness is None:
            raise KeyError(f"Active session '{session_id}' not found.")
        if not isinstance(harness, TaskProvider):
            raise NotImplementedError(f"Harness '{harness.capabilities().id}' does not implement TaskProvider.")
        return harness

    async def create_task(
        self,
        session_id: str,
        *,
        title: str,
        instruction: str,
        trigger_keywords: list[str] | None = None,
        expires_at_ns: int | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        provider = self._require_provider(session_id)
        task = await provider.create_task(
            title=title,
            instruction=instruction,
            trigger_keywords=trigger_keywords,
            expires_at_ns=expires_at_ns,
            metadata=metadata,
        )
        return task.to_dict()

    async def cancel_task(self, session_id: str, task_id: str) -> dict[str, Any] | None:
        provider = self._require_provider(session_id)
        task = await provider.cancel_task(task_id)
        return task.to_dict() if task else None

    async def list_tasks(self, session_id: str, *, active_only: bool = False) -> list[dict[str, Any]]:
        provider = self._require_provider(session_id)
        return [t.to_dict() for t in await provider.list_tasks(active_only=active_only)]
