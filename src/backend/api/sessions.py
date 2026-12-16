from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from services.visitor_sessions import COOKIE, owner_id
from services.session_service import SessionValidationError


class SessionTitle(BaseModel):
    title: str

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str) -> str:
        value = value.strip()
        if not 1 <= len(value) <= 100 or any(ord(c) < 32 or 127 <= ord(c) <= 159 for c in value):
            raise ValueError("Session titles require 1–100 characters without control characters.")
        return value


class RenameSessionRequest(SessionTitle):
    expected_revision: int = Field(ge=0, lt=2**63 - 1)


class CreateSessionRequest(BaseModel):
    profile_id: str | None = None
    harness_id: str | None = None
    model_id: str | None = None
    transport_id: str | None = None
    device_type: str | None = None
    device_id: str | None = None
    title: str | None = None

    @field_validator("title")
    @classmethod
    def validate_title(cls, value: str | None) -> str | None:
        return SessionTitle.validate_title(value) if value and value.strip() else None

    capture: dict[str, Any] = Field(default_factory=dict)
    runtime: dict[str, Any] = Field(default_factory=dict)
    api_key: str | None = None
    base_url: str | None = None


def build_sessions_router(visitors=None) -> APIRouter:
    router = APIRouter(prefix="/v2/sessions", tags=["sessions"])

    @router.post("")
    async def create_session(body: CreateSessionRequest, request: Request, response: Response):
        container = request.app.state.platform
        try:
            if visitors:
                session = await visitors.create(request, response, body)
            else:
                session = await container.session_service.create_session(**body.model_dump())
            return {"status": "ok", "session": session}
        except SessionValidationError as exc:
            raise HTTPException(
                status_code=422,
                detail={"message": str(exc), "errors": exc.errors, "warnings": exc.warnings},
            ) from exc

    @router.get("")
    async def list_sessions(request: Request, limit: int = 100):
        container = request.app.state.platform
        if visitors:
            sessions = container.session_store.for_owner(owner_id(request.cookies.get(COOKIE, "")), limit)
            for session in sessions:
                session["active"] = container.harness_service.get(session["session_id"]) is not None
        else:
            sessions = container.session_service.list_sessions(limit=limit)
        return {"status": "ok", "sessions": sessions}

    @router.get("/{session_id}/title")
    async def get_title(session_id: str, request: Request):
        session = request.app.state.platform.session_store.get(session_id)
        if session is None:
            raise HTTPException(status_code=404, detail="Unknown session.")
        return {"status": "ok", "session_id": session_id, "title": session["title"],
                "title_revision": session["title_revision"]}

    @router.patch("/{session_id}/title")
    async def rename_session(session_id: str, body: RenameSessionRequest, request: Request):
        store = request.app.state.platform.session_store
        changed = store.rename(session_id, body.title, body.expected_revision)
        current = await get_title(session_id, request)
        if not changed:
            return JSONResponse({"error": {"code": "session_title_conflict",
                                            "details": {"current": current}}}, status_code=409)
        return current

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
        if visitors:
            visitors.touched.pop(session_id, None)
        if not sess:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return {"status": "ok", "session": sess}

    @router.delete("/{session_id}")
    async def delete_session(session_id: str, request: Request):
        container = request.app.state.platform
        deleted = await container.session_service.delete_session(session_id)
        if visitors:
            visitors.touched.pop(session_id, None)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found.")
        return {"status": "ok", "deleted": True, "session_id": session_id}

    return router
