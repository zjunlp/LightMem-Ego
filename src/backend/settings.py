from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from playground_policy import PlaygroundPolicy


@lru_cache(maxsize=1)
def _worker_defaults() -> dict[str, Any]:
    return _load_yaml(_resolve_repo_root() / "configs" / "app.yaml").get("app") or {}


def _media_root(backend_root: Path, storage: dict[str, Any]) -> Path:
    override = os.getenv("LIGHTMEM_MEDIA_ROOT")
    if override:
        return Path(override).resolve()
    return backend_root / storage.get("media_root", "runtime/online_sessions")


def sessions_root() -> Path:
    return _media_root(Path(__file__).resolve().parent, _worker_defaults().get("storage") or {})


def cors_origins(section: dict[str, Any] | None = None) -> list[str]:
    config = _worker_defaults() if section is None else section
    override = os.getenv("EM2MEM_CORS_ORIGINS")
    origins = list(config.get("cors_origins", []))
    if section is not None:
        origins.extend(config.get("platform_extra_origins", []))
    if override is not None:
        origins = override.split(",")
    return [item.strip() for item in origins if item.strip()]


def runtime_root() -> Path:
    """Shared parent of media, queues and worker state for this deployment."""
    return sessions_root().parent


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
    playground: PlaygroundPolicy
    auto_simulation: bool
    enable_chat_api: bool
    harness_plugins: str
    default_profile: str
    openai_api_key: str = field(repr=False)
    openai_base_url: str
    default_model: str
    max_frame_bytes: int = 8 * 1024 * 1024
    max_audio_bytes: int = 8 * 1024 * 1024
    default_queue_capacity: int = 64
    app_config: dict[str, Any] = field(default_factory=dict)
    enable_prostream: bool = False
    prostream_voice_dir: str = ""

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

        def ingress_limit(env, key):
            value = int(os.getenv(env) or ingress_cfg.get(key, 8 * 1024 * 1024))
            if value <= 0:
                raise ValueError(f"{key} must be positive")
            return value

        resolved_db = db_path or os.getenv("LIGHTMEM_PLATFORM_DB") or (
            backend_root / storage_cfg.get("db_path", "runtime/platform_state.sqlite3")
        )
        public = PlaygroundPolicy.load(app_section.get("playground") or {})

        return cls(
            repo_root=root,
            backend_root=backend_root,
            configs_dir=configs_dir,
            protocols_dir=protocols_dir,
            db_path=Path(resolved_db),
            media_root=_media_root(backend_root, storage_cfg),
            cors_origins=cors_origins(app_section),
            playground=public,
            enable_prostream=os.getenv("LIGHTMEM_ENABLE_PROSTREAM") == "1" and not public.enabled,
            prostream_voice_dir=os.getenv("LIGHTMEM_PROSTREAM_VOICE", ""),
            auto_simulation=os.getenv("LIGHTMEM_AUTO_SIMULATION") == "1",
            enable_chat_api=os.getenv("LIGHTMEM_ENABLE_CHAT_API") == "1" and not public.enabled,
            harness_plugins=os.getenv("LIGHTMEM_HARNESS_PLUGINS", ""),
            default_profile=app_section.get("default_profile", ""),
            openai_api_key=os.getenv("OPENAI_API_KEY", ""),
            openai_base_url=os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            default_model=os.getenv("EM2MEM_QUERY_RESPOND_MODEL", "gpt-4o-mini"),
            max_frame_bytes=ingress_limit("EM2MEM_FRAME_STREAM_MAX_BYTES", "max_frame_bytes"),
            max_audio_bytes=ingress_limit("EM2MEM_AUDIO_CHUNK_MAX_BYTES", "max_audio_bytes"),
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
