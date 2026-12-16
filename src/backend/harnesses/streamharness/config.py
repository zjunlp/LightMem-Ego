from __future__ import annotations

import os
from typing import Any

from streamharness import HarnessConfig


def map_config(config: dict[str, Any]) -> HarnessConfig:
    runtime_cfg = config.get("runtime") or {}
    model_id = str(config.get("model_id") or "mock-vlm")
    provider = str(config.get("model_provider") or ("mock" if model_id == "mock-vlm" else "openai_compatible"))
    return HarnessConfig(
        session_id=str(config.get("session_id") or "session_default"),
        model_id=model_id,
        model_provider=provider,
        api_key=str(config.get("api_key") or os.getenv("OPENAI_API_KEY", "")),
        base_url=str(config.get("base_url") or os.getenv("OPENAI_BASE_URL", "")),
        proactive_enabled=bool(runtime_cfg.get("proactive", config.get("proactive_enabled", True))),
        memory_enabled=bool(runtime_cfg.get("memory", config.get("memory_enabled", True))),
        buffer_capacity=int(runtime_cfg.get("buffer_capacity", 32)),
        recent_n=int(runtime_cfg.get("recent_n", 8)),
        min_perception_interval_s=float(runtime_cfg.get("min_perception_interval_s", 0.25)),
        min_proactive_interval_s=float(runtime_cfg.get("min_proactive_interval_s", 0.5)),
        dedup_cooldown_s=float(runtime_cfg.get("dedup_cooldown_s", 10.0)),
        max_query_images=int(runtime_cfg.get("max_query_images", 6)),
        extra=dict(runtime_cfg),
    )
