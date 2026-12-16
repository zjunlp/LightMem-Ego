from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field


class CreateTaskBody(BaseModel):
    title: str
    instruction: str
    trigger_keywords: list[str] = Field(default_factory=list)
    expires_at_ns: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def build_tasks_router() -> APIRouter:
    router = APIRouter(prefix="/v2/sessions/{session_id}/tasks", tags=["tasks"])

    @router.get("")
    async def list_tasks(session_id: str, request: Request, active_only: bool = False):
        container = request.app.state.platform
        try:
            tasks = await container.task_service.list_tasks(session_id, active_only=active_only)
            return {"status": "ok", "session_id": session_id, "tasks": tasks}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc

    @router.post("")
    async def create_task(session_id: str, body: CreateTaskBody, request: Request):
        container = request.app.state.platform
        try:
            task = await container.task_service.create_task(
                session_id,
                title=body.title,
                instruction=body.instruction,
                trigger_keywords=body.trigger_keywords,
                expires_at_ns=body.expires_at_ns,
                metadata=body.metadata,
            )
            return {"status": "ok", "task": task}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc

    @router.post("/{task_id}/cancel")
    async def cancel_task(session_id: str, task_id: str, request: Request):
        container = request.app.state.platform
        try:
            task = await container.task_service.cancel_task(session_id, task_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        if not task:
            raise HTTPException(status_code=404, detail=f"Task '{task_id}' not found.")
        return {"status": "ok", "task": task}

    return router
