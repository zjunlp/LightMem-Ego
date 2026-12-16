from __future__ import annotations

from typing import Any

from streamharness import HarnessConfig


def map_config(config: dict[str, Any]) -> HarnessConfig:
    runtime_cfg = config.get("runtime") or {}
    model_id = str(config.get("model_id") or "mock-vlm")
    provider = str(config.get("model_provider") or ("mock" if model_id == "mock-vlm" else "openai_compatible"))
    defaults = HarnessConfig()
    return HarnessConfig(
        session_id=str(config.get("session_id") or "session_default"),
        model_id=model_id,
        model_provider=provider,
        api_key=str(config.get("api_key") or ""),
        base_url=str(config.get("base_url") or ""),
        proactive_enabled=bool(runtime_cfg.get("proactive", config.get("proactive_enabled", True))),
        memory_enabled=bool(runtime_cfg.get("memory", config.get("memory_enabled", True))),
        buffer_capacity=int(runtime_cfg.get("buffer_capacity", defaults.buffer_capacity)),
        recent_n=int(runtime_cfg.get("recent_n", defaults.recent_n)),
        min_perception_interval_s=float(runtime_cfg.get("min_perception_interval_s", defaults.min_perception_interval_s)),
        min_proactive_interval_s=float(runtime_cfg.get("min_proactive_interval_s", defaults.min_proactive_interval_s)),
        dedup_cooldown_s=float(runtime_cfg.get("dedup_cooldown_s", defaults.dedup_cooldown_s)),
        max_query_images=int(runtime_cfg.get("max_query_images", defaults.max_query_images)),
        extra=dict(runtime_cfg),
    )
