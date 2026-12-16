from fastapi import FastAPI

from .devices import build_devices_router
from .events import build_events_router
from .harnesses import build_harnesses_router
from .health import build_health_router
from .interactions import build_interactions_router
from .memories import build_memories_router
from .models import build_models_router
from .sessions import build_sessions_router
from .streams import build_streams_router
from .tasks import build_tasks_router


def register_platform_routers(app: FastAPI) -> None:
    app.include_router(build_health_router())
    app.include_router(build_harnesses_router())
    app.include_router(build_models_router())
    app.include_router(build_sessions_router())
    app.include_router(build_streams_router())
    app.include_router(build_devices_router())
    app.include_router(build_interactions_router())
    app.include_router(build_memories_router())
    app.include_router(build_tasks_router())
    app.include_router(build_events_router())
