import asyncio
from contextlib import suppress
from fastapi import FastAPI, Depends
from services.visitor_sessions import VisitorSessions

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
    if app.state.platform.settings.enable_prostream:
        from .duplex import build_duplex_router
        app.include_router(build_duplex_router())

    if app.state.platform.settings.playground.enabled:
        # Separate URL namespace so disabling this feature fails closed at the proxy.
        visitors = VisitorSessions(app.state.platform)
        for router in (build_sessions_router(visitors), build_streams_router(visitor=True),
                       build_interactions_router(), build_memories_router(),
                       build_tasks_router(), build_events_router()):
            app.include_router(router, prefix="/play", dependencies=[Depends(visitors.authorize)])

        @app.on_event("startup")
        async def start_expiry():
            app.state.expiry = asyncio.create_task(visitors.expire_idle())

        @app.on_event("shutdown")
        async def stop_expiry():
            app.state.expiry.cancel()
            with suppress(asyncio.CancelledError):
                await app.state.expiry
