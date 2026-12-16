from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Header, HTTPException, Request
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

    @router.get("/graph")
    async def graph(session_id: str, request: Request, scale: str = "30sec"):
        provider = request.app.state.platform.memory_service.versioned(session_id)
        return await provider.memory_graph(scale)

    @router.put("/30sec")
    async def revise(session_id: str, request: Request, body: dict[str, Any], idempotency_key: str = Header()):
        provider = request.app.state.platform.memory_service.versioned(session_id)
        return await provider.revise_memory(body, idempotency_key, rollback=False)

    @router.post("/30sec/rollback")
    async def rollback(session_id: str, request: Request, body: dict[str, Any], idempotency_key: str = Header()):
        provider = request.app.state.platform.memory_service.versioned(session_id)
        return await provider.revise_memory(body, idempotency_key, rollback=True)

    @router.get("/{memory_id}")
    async def get_memory(session_id: str, memory_id: str, request: Request):
        try:
            item = await request.app.state.platform.memory_service.get_memory(session_id, memory_id)
        except KeyError as exc:
            raise HTTPException(404, str(exc)) from exc
        except NotImplementedError as exc:
            raise HTTPException(501, str(exc)) from exc
        if not item:
            raise HTTPException(404, "Memory not found.")
        return {"status": "ok", "memory": item}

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
