from __future__ import annotations

import logging
from pathlib import Path
import sys
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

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
    legacy_app: FastAPI | None = None
    if include_legacy:
        try:
            import api_server  # noqa: WPS433

            legacy_app = api_server.app
        except Exception as exc:  # pragma: no cover - fallback when optional legacy deps are absent
            logger.warning("Legacy api_server could not be imported (%s); starting standalone v2 platform app.", exc)

    if legacy_app is not None:
        app = legacy_app
        app.title = "LightMem-Ego Platform API"
        app.version = "0.2.0"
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
