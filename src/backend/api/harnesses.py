from __future__ import annotations

from fastapi import APIRouter, Request


def build_harnesses_router() -> APIRouter:
    router = APIRouter(prefix="/v2", tags=["harnesses"])

    @router.get("/harnesses")
    async def list_harnesses(request: Request):
        container = request.app.state.platform
        return {"status": "ok", "harnesses": container.harness_service.list_available()}

    @router.get("/profiles")
    async def list_profiles(request: Request):
        container = request.app.state.platform
        return {"status": "ok", "profiles": container.session_service.list_profiles()}

    @router.get("/transports")
    async def list_transports(request: Request):
        container = request.app.state.platform
        return {"status": "ok", "transports": container.source_registry.list_transports()}

    return router
