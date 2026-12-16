from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel


class SearchMemoryBody(BaseModel):
    query: str
    tier: str | None = None
    limit: int = 8


class UpdateMemoryBody(BaseModel):
    content: str
    metadata: dict[str, Any] | None = None


def build_memories_router() -> APIRouter:
    router = APIRouter(prefix="/v2/sessions/{session_id}/memories", tags=["memories"])

    @router.get("")
    async def list_memories(session_id: str, request: Request, tier: str | None = None, limit: int = 100):
        container = request.app.state.platform
        try:
            items = await container.memory_service.list_memories(session_id, tier=tier, limit=limit)
            return {"status": "ok", "session_id": session_id, "count": len(items), "memories": items}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc

    @router.post("/search")
    async def search_memories(session_id: str, body: SearchMemoryBody, request: Request):
        container = request.app.state.platform
        try:
            items = await container.memory_service.search_memories(
                session_id, body.query, tier=body.tier, limit=body.limit
            )
            return {"status": "ok", "session_id": session_id, "count": len(items), "memories": items}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc

    @router.put("/{memory_id}")
    async def update_memory(session_id: str, memory_id: str, body: UpdateMemoryBody, request: Request):
        container = request.app.state.platform
        try:
            updated = await container.memory_service.update_memory(
                session_id, memory_id, body.content, metadata=body.metadata
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        if not updated:
            raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found.")
        return {"status": "ok", "memory": updated}

    @router.delete("/{memory_id}")
    async def delete_memory(session_id: str, memory_id: str, request: Request):
        container = request.app.state.platform
        try:
            deleted = await container.memory_service.delete_memory(session_id, memory_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Memory '{memory_id}' not found.")
        return {"status": "ok", "deleted": True, "memory_id": memory_id}

    return router
