from __future__ import annotations

from fastapi import APIRouter, Request


def build_health_router() -> APIRouter:
    router = APIRouter(prefix="/v2", tags=["platform-health"])

    @router.get("/health")
    async def health(request: Request):
        container = request.app.state.platform
        return {
            "status": "ok",
            "platform": "LightMem-Ego",
            "version": "0.2.0",
            "protocol_version": "1.0.0",
            "active_sessions": len(container.session_router.active_session_ids()),
            "registered_harnesses": [h["id"] for h in container.harness_service.list_available()],
        }

    @router.get("/capabilities")
    async def capabilities(request: Request):
        container = request.app.state.platform
        return {
            "status": "ok",
            "protocol_version": "1.0.0",
            "harnesses": container.harness_service.list_available(),
            "models": container.model_service.list_models(),
            "transports": container.source_registry.list_transports(),
            "devices": container.source_registry.list_device_templates(),
            "profiles": container.session_service.list_profiles(),
        }

    return router
