from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from services.session_service import SessionValidationError


class CreateSessionRequest(BaseModel):
    profile_id: str | None = None
    harness_id: str | None = None
    model_id: str | None = None
    transport_id: str | None = None
    device_type: str | None = None
    device_id: str | None = None
    title: str | None = None
    capture: dict[str, Any] = Field(default_factory=dict)
    runtime: dict[str, Any] = Field(default_factory=dict)
    api_key: str | None = None
    base_url: str | None = None


def build_sessions_router() -> APIRouter:
    router = APIRouter(prefix="/v2/sessions", tags=["sessions"])

    @router.post("")
    async def create_session(body: CreateSessionRequest, request: Request):
        container = request.app.state.platform
        try:
            session = await container.session_service.create_session(
                profile_id=body.profile_id,
                harness_id=body.harness_id,
                model_id=body.model_id,
                transport_id=body.transport_id,
                device_type=body.device_type,
                device_id=body.device_id,
                title=body.title,
                capture=body.capture,
                runtime=body.runtime,
                api_key=body.api_key,
                base_url=body.base_url,
            )
            return {"status": "ok", "session": session}
        except SessionValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail={"message": str(exc), "errors": exc.errors, "warnings": exc.warnings},
            ) from exc

    @router.get("")
    async def list_sessions(request: Request, limit: int = 100):
        container = request.app.state.platform
        return {"status": "ok", "sessions": container.session_service.list_sessions(limit=limit)}

    @router.get("/{session_id}")
    async def get_session(session_id: str, request: Request):
        container = request.app.state.platform
        sess = container.session_service.get_session(session_id)
        if not sess:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return {"status": "ok", "session": sess}

    @router.post("/{session_id}/stop")
    async def stop_session(session_id: str, request: Request):
        container = request.app.state.platform
        sess = await container.session_service.stop_session(session_id)
        if not sess:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return {"status": "ok", "session": sess}

    @router.delete("/{session_id}")
    async def delete_session(session_id: str, request: Request):
        container = request.app.state.platform
        deleted = await container.session_service.delete_session(session_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return {"status": "ok", "deleted": True, "session_id": session_id}

    return router
