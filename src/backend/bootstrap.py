from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from harnesses import (
    create_em2mem_adapter,
    create_streamharness_adapter,
    get_em2mem_capabilities,
    get_streamharness_capabilities,
)
from ingress import IngressGateway, IngressMetrics, ObservationValidator, SessionRouter
from registries import CompatibilityValidator, HarnessRegistry, ModelRegistry, SourceRegistry
from services import (
    DeviceService,
    EventService,
    HarnessService,
    InteractionService,
    MediaService,
    MemoryService,
    ModelService,
    SessionService,
    TaskService,
)
from settings import PlatformSettings
from storage import DeviceStore, EventStore, MediaStore, PlatformDatabase, SessionStore


@dataclass
class PlatformContainer:
    settings: PlatformSettings
    db: PlatformDatabase
    session_store: SessionStore
    device_store: DeviceStore
    event_store: EventStore
    media_store: MediaStore
    harness_registry: HarnessRegistry
    model_registry: ModelRegistry
    source_registry: SourceRegistry
    compatibility: CompatibilityValidator
    session_router: SessionRouter
    ingress_gateway: IngressGateway
    event_service: EventService
    harness_service: HarnessService
    model_service: ModelService
    device_service: DeviceService
    session_service: SessionService
    interaction_service: InteractionService
    memory_service: MemoryService
    task_service: TaskService
    media_service: MediaService

    def close(self) -> None:
        self.db.close()


def build_platform_container(*, repo_root: Path | None = None, db_path: Path | None = None) -> PlatformContainer:
    settings = PlatformSettings.load(repo_root=repo_root, db_path=db_path)

    db = PlatformDatabase(settings.db_path)
    session_store = SessionStore(db)
    device_store = DeviceStore(db)
    event_store = EventStore(db)
    media_store = MediaStore(settings.media_root)

    harness_registry = HarnessRegistry()
    harness_registry.register(get_em2mem_capabilities(), create_em2mem_adapter)
    harness_registry.register(get_streamharness_capabilities(), create_streamharness_adapter)

    model_registry = ModelRegistry()
    models_yaml = settings.load_yaml_dir("models")
    all_models: list[dict[str, Any]] = []
    for cfg in models_yaml.values():
        if isinstance(cfg.get("models"), list):
            all_models.extend(cfg["models"])
        elif cfg.get("id"):
            all_models.append(cfg)
    model_registry.load_from_dicts(all_models)

    source_registry = SourceRegistry()
    source_registry.load_devices(settings.load_yaml_dir("devices"))

    compatibility = CompatibilityValidator(harness_registry, model_registry, source_registry)

    session_router = SessionRouter()
    validator = ObservationValidator(
        max_frame_bytes=settings.max_frame_bytes,
        max_audio_bytes=settings.max_audio_bytes,
    )
    ingress_metrics = IngressMetrics()
    ingress_gateway = IngressGateway(session_router, validator, ingress_metrics, media_store)

    event_service = EventService(event_store)
    harness_service = HarnessService(harness_registry, event_service)
    model_service = ModelService(model_registry, compatibility)
    device_service = DeviceService(device_store, source_registry)
    profiles = settings.load_yaml_dir("profiles")
    session_service = SessionService(
        session_store=session_store,
        event_store=event_store,
        harness_service=harness_service,
        model_registry=model_registry,
        compatibility=compatibility,
        session_router=session_router,
        device_service=device_service,
        event_service=event_service,
        profiles=profiles,
    )
    interaction_service = InteractionService(harness_service)
    memory_service = MemoryService(harness_service)
    task_service = TaskService(harness_service)
    media_service = MediaService(media_store)

    return PlatformContainer(
        settings=settings,
        db=db,
        session_store=session_store,
        device_store=device_store,
        event_store=event_store,
        media_store=media_store,
        harness_registry=harness_registry,
        model_registry=model_registry,
        source_registry=source_registry,
        compatibility=compatibility,
        session_router=session_router,
        ingress_gateway=ingress_gateway,
        event_service=event_service,
        harness_service=harness_service,
        model_service=model_service,
        device_service=device_service,
        session_service=session_service,
        interaction_service=interaction_service,
        memory_service=memory_service,
        task_service=task_service,
        media_service=media_service,
    )
