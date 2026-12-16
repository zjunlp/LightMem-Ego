from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
import uuid

from ingress.session_router import SessionRouter
from registries.compatibility import CompatibilityValidator
from registries.model_registry import ModelRegistry
from services.device_service import DeviceService
from services.event_service import EventService
from services.harness_service import HarnessService
from storage.event_store import EventStore
from storage.session_store import SessionStore


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


class SessionValidationError(ValueError):
    def __init__(self, errors: list[str], warnings: list[str] | None = None) -> None:
        super().__init__("; ".join(errors))
        self.errors = errors
        self.warnings = warnings or []


class SessionService:
    """
    Manages the full Session lifecycle:
    compatibility validation -> config freeze -> harness start -> ingress route binding -> rollback on failure.
    """

    def __init__(
        self,
        *,
        session_store: SessionStore,
        event_store: EventStore,
        harness_service: HarnessService,
        model_registry: ModelRegistry,
        compatibility: CompatibilityValidator,
        session_router: SessionRouter,
        device_service: DeviceService,
        event_service: EventService,
        profiles: dict[str, dict[str, Any]],
    ) -> None:
        self.session_store = session_store
        self.event_store = event_store
        self.harness_service = harness_service
        self.model_registry = model_registry
        self.compatibility = compatibility
        self.session_router = session_router
        self.device_service = device_service
        self.event_service = event_service
        self.profiles = profiles

    def list_profiles(self) -> list[dict[str, Any]]:
        return list(self.profiles.values())

    async def create_session(
        self,
        *,
        profile_id: str | None = None,
        harness_id: str | None = None,
        model_id: str | None = None,
        transport_id: str | None = None,
        device_type: str | None = None,
        device_id: str | None = None,
        title: str | None = None,
        capture: dict[str, Any] | None = None,
        runtime: dict[str, Any] | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
    ) -> dict[str, Any]:
        profile = self.profiles.get(profile_id) if profile_id else None
        if profile_id and not profile:
            raise SessionValidationError([f"Unknown profile '{profile_id}'."])

        source_cfg = (profile or {}).get("source") or {}
        resolved_harness = harness_id or (profile or {}).get("harness") or "streamharness"
        resolved_model = model_id or (profile or {}).get("model") or "gpt-4o-mini"
        resolved_transport = transport_id or source_cfg.get("transport") or "http_frame_audio"
        resolved_device_type = device_type or source_cfg.get("device") or "browser"
        resolved_capture = dict((profile or {}).get("capture") or {"target_fps": 1, "resolution": [1280, 720]})
        if capture:
            resolved_capture.update(capture)
        resolved_runtime = dict((profile or {}).get("runtime") or {})
        if runtime:
            resolved_runtime.update(runtime)

        report = self.compatibility.validate(
            harness_id=resolved_harness,
            model_id=resolved_model,
            transport_id=resolved_transport,
            device_type=resolved_device_type,
            proactive_requested=bool(resolved_runtime.get("proactive", False)),
        )
        if not report.compatible:
            raise SessionValidationError(report.errors, report.warnings)

        model_desc = self.model_registry.get(resolved_model)
        session_id = f"sess_{resolved_harness[:4]}_{uuid.uuid4().hex[:10]}"
        frozen_config: dict[str, Any] = {
            "session_id": session_id,
            "profile_id": profile_id,
            "harness_id": resolved_harness,
            "model_id": resolved_model,
            "model_provider": model_desc.provider if model_desc else "openai_compatible",
            "transport_id": resolved_transport,
            "device_type": resolved_device_type,
            "capture": resolved_capture,
            "runtime": resolved_runtime,
        }
        # Runtime-only credentials (never persisted into SQLite frozen_config_json)
        harness_init_config = dict(frozen_config)
        if api_key:
            harness_init_config["api_key"] = api_key
        if base_url:
            harness_init_config["base_url"] = base_url

        harness_started = False
        try:
            harness = await self.harness_service.start_instance(session_id, resolved_harness, harness_init_config)
            harness_started = True
            self.session_router.bind(session_id, harness)
            caps = harness.capabilities().to_dict()
            record = {
                "session_id": session_id,
                "title": (title or "").strip() or f"{caps['name']} · {session_id[-6:]}",
                "profile_id": profile_id,
                "harness_id": resolved_harness,
                "harness_version": caps.get("version", "0.1.0"),
                "model_id": resolved_model,
                "device_type": resolved_device_type,
                "transport_id": resolved_transport,
                "status": "running",
                "created_at": _utc_now(),
                "stopped_at": None,
                "frozen_config": frozen_config,
                "capabilities": caps,
            }
            self.session_store.save(record)
            if device_id:
                self.device_service.register(device_id=device_id, device_type=resolved_device_type, capture_profile=resolved_capture)
                self.device_service.bind_session(device_id, session_id, capture_profile=resolved_capture)
            record["warnings"] = report.warnings
            return record
        except Exception:
            # Transactional rollback of partially created resources
            self.session_router.unbind(session_id)
            if harness_started:
                await self.harness_service.stop_instance(session_id)
            raise

    def list_sessions(self, *, limit: int = 100) -> list[dict[str, Any]]:
        sessions = self.session_store.list(limit=limit)
        for sess in sessions:
            sess["active"] = self.harness_service.get(sess["session_id"]) is not None
        return sessions

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        sess = self.session_store.get(session_id)
        if not sess:
            return None
        harness = self.harness_service.get(session_id)
        sess["active"] = harness is not None
        if harness is not None:
            sess["runtime_snapshot"] = harness.runtime_snapshot()
        return sess

    async def stop_session(self, session_id: str) -> dict[str, Any] | None:
        sess = self.session_store.get(session_id)
        if not sess:
            return None
        self.session_router.unbind(session_id)
        await self.harness_service.stop_instance(session_id)
        self.event_service.close_session_subscribers(session_id)
        stopped_at = _utc_now()
        self.session_store.update_status(session_id, "stopped", stopped_at=stopped_at)
        sess["status"] = "stopped"
        sess["stopped_at"] = stopped_at
        sess["active"] = False
        return sess

    async def delete_session(self, session_id: str) -> bool:
        await self.stop_session(session_id)
        self.event_store.delete_session_events(session_id)
        return self.session_store.delete(session_id)
