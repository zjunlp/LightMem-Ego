from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from registries.source_registry import SourceRegistry
from storage.device_store import DeviceStore


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class DeviceService:
    """Handles device registration, Session binding, capture profile negotiation, and telemetry updates."""

    def __init__(self, device_store: DeviceStore, source_registry: SourceRegistry) -> None:
        self.device_store = device_store
        self.source_registry = source_registry

    def register(
        self,
        *,
        device_id: str,
        device_type: str = "browser",
        name: str | None = None,
        capture_profile: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        tpl = self.source_registry.get_device_template(device_type) or {}
        default_profile = dict(tpl.get("default_capture_profile") or {"target_fps": 1, "resolution": [1280, 720]})
        if capture_profile:
            default_profile.update(capture_profile)
        existing = self.device_store.get(device_id)
        record = {
            "device_id": device_id,
            "device_type": device_type,
            "name": name or (existing["name"] if existing else device_id),
            "session_id": existing["session_id"] if existing else None,
            "capture_profile": default_profile,
            "telemetry": existing["telemetry"] if existing else {},
            "updated_at": _utc_now(),
        }
        return self.device_store.save(record)

    def bind_session(self, device_id: str, session_id: str | None, *, capture_profile: dict[str, Any] | None = None) -> dict[str, Any]:
        device = self.device_store.get(device_id)
        if not device:
            device = self.register(device_id=device_id)
        device["session_id"] = session_id
        if capture_profile:
            device["capture_profile"].update(capture_profile)
        device["updated_at"] = _utc_now()
        return self.device_store.save(device)

    def update_telemetry(self, device_id: str, telemetry: dict[str, Any]) -> dict[str, Any]:
        device = self.device_store.get(device_id)
        if not device:
            device = self.register(device_id=device_id)
        device["telemetry"].update(telemetry)
        device["updated_at"] = _utc_now()
        return self.device_store.save(device)

    def list_devices(self) -> list[dict[str, Any]]:
        return self.device_store.list()

    def get_device(self, device_id: str) -> dict[str, Any] | None:
        return self.device_store.get(device_id)
