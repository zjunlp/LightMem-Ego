from __future__ import annotations

import logging
from pathlib import Path
import sys
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from contracts.errors import HarnessError
from api import register_platform_routers
from bootstrap import PlatformContainer, build_platform_container

logger = logging.getLogger("lightmem.platform")


def attach_platform_to_app(
    app: FastAPI,
    *,
    repo_root: Path | None = None,
    db_path: Path | None = None,
) -> PlatformContainer:
    """Attaches PlatformContainer and all modular /v2/* API routers onto a FastAPI instance."""
    if getattr(app.state, "platform_attached", False):
        return app.state.platform

    container = build_platform_container(repo_root=repo_root, db_path=db_path)
    app.state.platform = container
    app.state.platform_attached = True
    register_platform_routers(app)

    @app.exception_handler(HarnessError)
    async def harness_error(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status_code)

    @app.on_event("shutdown")
    async def close_sessions():
        for sid in container.session_router.active_session_ids():
            try:
                await container.session_service.stop_session(sid)
            except Exception:
                logger.exception("Failed to stop session %s", sid)

    return container


def create_app(
    *,
    include_legacy: bool = True,
    repo_root: Path | None = None,
    db_path: Path | None = None,
) -> FastAPI:
    """
    Creates the unified LightMem-Ego Platform FastAPI application.
    - When `include_legacy=True` (default), reuses and extends the legacy EM²Mem Online routes
      so existing Web / Rokid / Docker clients continue working with zero breakage.
    - Always attaches the modular v2 Platform API (`/v2/*`).
    """
    if include_legacy:
        from api.em2mem import app as em2mem_app

        # Do not mutate the global legacy app or reuse another container's paths.
        app = FastAPI(title="LightMem-Ego Platform API", version="0.2.0",
                      middleware=list(em2mem_app.user_middleware))
        app.include_router(em2mem_app.router)
        attach_platform_to_app(app, repo_root=repo_root, db_path=db_path)
        return app

    app = FastAPI(title="LightMem-Ego Platform API", version="0.2.0")
    container = attach_platform_to_app(app, repo_root=repo_root, db_path=db_path)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=container.settings.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/ping")
    async def ping() -> dict[str, Any]:
        return {"status": "ok", "message": "LightMem-Ego Platform API is running"}

    return app


app = create_app(include_legacy=True)


if __name__ == "__main__":
    import os
    import uvicorn

    host = os.getenv("EM2MEM_API_HOST", "0.0.0.0")
    port = int(os.getenv("EM2MEM_API_PORT", "8000"))
    uvicorn.run("main:app", host=host, port=port, reload=False)
