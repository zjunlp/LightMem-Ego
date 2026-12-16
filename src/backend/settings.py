from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
from typing import Any

import yaml


def _resolve_repo_root() -> Path:
    here = Path(__file__).resolve()
    for candidate in (here.parents[2], here.parents[1], here.parent):
        if (candidate / "configs").is_dir():
            return candidate
    return here.parents[2]


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    return data if isinstance(data, dict) else {}


@dataclass
class PlatformSettings:
    repo_root: Path
    backend_root: Path
    configs_dir: Path
    protocols_dir: Path
    db_path: Path
    media_root: Path
    cors_origins: list[str]
    openai_api_key: str
    openai_base_url: str
    default_model: str
    max_frame_bytes: int = 8 * 1024 * 1024
    max_audio_bytes: int = 8 * 1024 * 1024
    default_queue_capacity: int = 64
    app_config: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def load(cls, *, repo_root: Path | None = None, db_path: Path | None = None) -> "PlatformSettings":
        root = repo_root or _resolve_repo_root()
        backend_root = root / "src" / "backend"
        if not backend_root.is_dir():
            backend_root = Path(__file__).resolve().parent
        configs_dir = root / "configs"
        protocols_dir = root / "src" / "protocols"
        app_cfg = _load_yaml(configs_dir / "app.yaml")
        app_section = app_cfg.get("app") or {}
        storage_cfg = app_section.get("storage") or {}
        ingress_cfg = app_section.get("ingress") or {}

        resolved_db = db_path or Path(
            os.getenv("LIGHTMEM_PLATFORM_DB", str(backend_root / str(storage_cfg.get("db_path", "runtime/platform_state.sqlite3"))))
        )
        resolved_media = Path(
            os.getenv("LIGHTMEM_MEDIA_ROOT", str(backend_root / str(storage_cfg.get("media_root", "online_sessions"))))
        )
        raw_cors = os.getenv(
            "EM2MEM_CORS_ORIGINS",
            "http://localhost:5173,http://127.0.0.1:5173,http://localhost:4173,http://127.0.0.1:4173,http://localhost:8080,https://lightmem-ego.zjukg.cn",
        )
        cors_origins = [origin.strip() for origin in raw_cors.split(",") if origin.strip()]
        if "*" not in cors_origins:
            # Allow localhost variations safely in dev
            pass

        return cls(
            repo_root=root,
            backend_root=backend_root,
            configs_dir=configs_dir,
            protocols_dir=protocols_dir,
            db_path=resolved_db,
            media_root=resolved_media,
            cors_origins=cors_origins,
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            default_model=os.getenv("EM2MEM_QUERY_RESPOND_MODEL", "gpt-4o-mini"),
            max_frame_bytes=int(os.getenv("EM2MEM_FRAME_STREAM_MAX_BYTES", str(ingress_cfg.get("max_frame_bytes", 8 * 1024 * 1024)))),
            max_audio_bytes=int(os.getenv("EM2MEM_AUDIO_CHUNK_MAX_BYTES", str(ingress_cfg.get("max_audio_bytes", 8 * 1024 * 1024)))),
            default_queue_capacity=int(ingress_cfg.get("default_queue_capacity", 64)),
            app_config=app_cfg,
        )

    def load_yaml_dir(self, subdir: str) -> dict[str, dict[str, Any]]:
        target = self.configs_dir / subdir
        if not target.is_dir():
            return {}
        result: dict[str, dict[str, Any]] = {}
        for path in sorted(target.glob("*.yaml")):
            data = _load_yaml(path)
            if data:
                key = str(data.get("id") or path.stem)
                result[key] = data
        return result
