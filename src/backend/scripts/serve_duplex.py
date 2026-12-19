"""Serve the private, single-process Playground and the local v2 API on loopback."""

import argparse
import asyncio
from contextlib import asynccontextmanager
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

from fastapi import FastAPI
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware
import uvicorn

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))


def configure(args):
    if os.getenv("LIGHTMEM_PUBLIC_PLAYGROUND") == "1":
        raise SystemExit("Use a private environment for the local duplex server.")
    if not (args.web / "index.html").is_file():
        raise SystemExit("Build src/clients/web first (npm run build).")
    for name in ("home", "python", "base", "adapter", "voice"):
        value = getattr(args, name)
        if value:
            os.environ["LIGHTMEM_PROSTREAM_" + name.upper()] = str(value.resolve())
    required = {
        "HOME": "prostream/inference.py",
        "PYTHON": "",
        "BASE": "config.json",
        "ADAPTER": "PROSTREAM_EXPORT_COMPLETE.json",
    }
    for name, suffix in required.items():
        value = os.getenv("LIGHTMEM_PROSTREAM_" + name)
        if not value or not (Path(value) / suffix).is_file():
            raise SystemExit(f"Configure --{name.lower()} for the local V4.3 worker.")
    if args.sample and (not args.sample.is_file() or args.sample.suffix.lower() not in {".mp4", ".webm"}):
        raise SystemExit("Expected a local WebM or MP4 sample.")
    if args.context is not None:
        if not 2048 <= args.context <= 131072:
            raise SystemExit("Use --context between 2048 and 131072 tokens.")
        os.environ["LIGHTMEM_PROSTREAM_CONTEXT"] = str(args.context)
    gpu = subprocess.check_output(
        ["nvidia-smi", "-i", str(args.device), "--query-gpu=uuid", "--format=csv,noheader"], text=True
    ).strip()
    if not gpu.startswith("GPU-") or "\n" in gpu:
        raise SystemExit("Choose exactly one GPU.")
    args.state.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.environ.update(
        LIGHTMEM_ENABLE_PROSTREAM="1",
        LIGHTMEM_PROSTREAM_DEVICE=gpu,
        CUDA_VISIBLE_DEVICES="",
        LIGHTMEM_MEDIA_ROOT=str(args.state / "sessions"),
        LIGHTMEM_PLATFORM_DB=str(args.state / "duplex.sqlite3"),
    )


async def expire_unused(platform):
    # Also cover an abandoned HTTP create when the browser left before the
    # checkpoint finished loading and no WebSocket ever connected.
    while True:
        await asyncio.sleep(15)
        for sid in platform.session_router.active_session_ids():
            session = platform.harness_service.get(sid)
            if session and getattr(session, "socket_active", None) is False:
                if monotonic() - session.last_activity > 120:
                    await platform.session_service.stop_session(sid)


def create_local_app(args):
    configure(args)
    from api import register_platform_routers
    from bootstrap import build_platform_container
    from contracts.errors import HarnessError

    platform = build_platform_container()
    api = FastAPI(title="LightMem-Ego local API")
    api.state.platform = platform
    register_platform_routers(api)

    @api.exception_handler(HarnessError)
    async def handle_harness_error(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=exc.status_code)

    @api.get("/v2/duplex/sample")
    async def sample():
        path = args.sample or args.web / "scenarios" / "04.mp4"
        return FileResponse(path, headers={"Cache-Control": "private, no-store"})

    @asynccontextmanager
    async def lifespan(app):
        watchdog = asyncio.create_task(expire_unused(platform))
        try:
            yield
        finally:
            watchdog.cancel()
            await asyncio.gather(watchdog, return_exceptions=True)
            await asyncio.gather(
                *(
                    platform.session_service.stop_session(sid)
                    for sid in platform.session_router.active_session_ids()
                )
            )
            platform.close()

    app = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])
    app.mount("/api", api)
    app.mount("/", StaticFiles(directory=args.web, html=True))
    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=17865)
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--context", type=int, help="Maximum visual KV tokens. Storage grows as needed.")
    parser.add_argument("--web", type=Path, default=BACKEND.parent / "clients" / "web" / "dist")
    parser.add_argument("--state", type=Path, default=BACKEND / "runtime" / "duplex")
    parser.add_argument("--sample", type=Path, help="One local demo video, available on loopback only")
    for name in ("home", "python", "base", "adapter", "voice"):
        parser.add_argument("--" + name, type=Path, help="Overrides LIGHTMEM_PROSTREAM_" + name.upper())
    args = parser.parse_args()
    uvicorn.run(
        create_local_app(args),
        host="127.0.0.1",
        port=args.port,
        ws_max_size=9 * 1024 * 1024,
        ws_per_message_deflate=False,
    )


if __name__ == "__main__":
    main()
