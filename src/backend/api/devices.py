from __future__ import annotations

from typing import Any

from fastapi import APIRouter, Request
from pydantic import BaseModel, Field


class DeviceRegisterBody(BaseModel):
    device_id: str
    device_type: str = "browser"
    name: str | None = None
    capture_profile: dict[str, Any] = Field(default_factory=dict)


class DeviceBindBody(BaseModel):
    session_id: str | None = None
    capture_profile: dict[str, Any] = Field(default_factory=dict)


class DeviceTelemetryBody(BaseModel):
    actual_fps: float | None = None
    resolution: list[int] | None = None
    dropped_frames: int | None = None
    temperature_c: float | None = None
    battery_pct: float | None = None
    network_rtt_ms: float | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


def build_devices_router() -> APIRouter:
    router = APIRouter(prefix="/v2/devices", tags=["devices"])

    @router.get("")
    async def list_devices(request: Request):
        container = request.app.state.platform
        return {
            "status": "ok",
            "devices": container.device_service.list_devices(),
            "templates": container.source_registry.list_device_templates(),
        }

    @router.post("/register")
    async def register_device(body: DeviceRegisterBody, request: Request):
        container = request.app.state.platform
        device = container.device_service.register(
            device_id=body.device_id,
            device_type=body.device_type,
            name=body.name,
            capture_profile=body.capture_profile,
        )
        return {"status": "ok", "device": device}

    @router.post("/{device_id}/bind")
    async def bind_device(device_id: str, body: DeviceBindBody, request: Request):
        container = request.app.state.platform
        device = container.device_service.bind_session(
            device_id,
            body.session_id,
            capture_profile=body.capture_profile,
        )
        return {"status": "ok", "device": device}

    @router.post("/{device_id}/telemetry")
    async def report_telemetry(device_id: str, body: DeviceTelemetryBody, request: Request):
        container = request.app.state.platform
        payload = body.model_dump(exclude_none=True)
        extra = payload.pop("extra", {})
        payload.update(extra)
        device = container.device_service.update_telemetry(device_id, payload)
        return {"status": "ok", "device": device}

    return router
