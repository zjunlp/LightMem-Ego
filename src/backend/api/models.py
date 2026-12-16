from __future__ import annotations

from fastapi import APIRouter, Request
from pydantic import BaseModel


class CompatibilityCheckRequest(BaseModel):
    harness_id: str
    model_id: str
    transport_id: str = "http_frame_audio"
    device_type: str = "browser"
    proactive_requested: bool = False


def build_models_router() -> APIRouter:
    router = APIRouter(prefix="/v2", tags=["models"])

    @router.get("/models")
    async def list_models(request: Request):
        container = request.app.state.platform
        return {"status": "ok", "models": container.model_service.list_models()}

    @router.post("/models/check")
    async def check_compatibility(body: CompatibilityCheckRequest, request: Request):
        container = request.app.state.platform
        report = container.model_service.check_compatibility(
            harness_id=body.harness_id,
            model_id=body.model_id,
            transport_id=body.transport_id,
            device_type=body.device_type,
            proactive_requested=body.proactive_requested,
        )
        return {"status": "ok", **report}

    return router
