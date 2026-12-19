from __future__ import annotations

import os
from urllib.parse import urlsplit
from typing import Any

from contracts.capabilities import ModelDescriptor


def _ready(provider, api_key_env, endpoint_env):
    if provider in {"mock", "prostream"}:
        return True
    if provider == "qwen_vl":
        return bool(os.getenv(endpoint_env))
    return provider in {"openai_compatible", "gemini_live"} and bool(os.getenv(api_key_env))


class ModelRegistry:
    """Maintains configured backbone models, endpoints, and capability metadata."""

    def __init__(self) -> None:
        self._models: dict[str, ModelDescriptor] = {}

    def register(self, descriptor: ModelDescriptor) -> None:
        self._models[descriptor.id] = descriptor

    def load_catalog(self, documents) -> None:
        for document in documents:
            self.load_from_dicts(document.get("models", [document]))

    def load_from_dicts(self, items: list[dict[str, Any]]) -> None:
        for item in items:
            model_id = str(item.get("id") or "").strip()
            if not model_id:
                continue
            provider = str(item.get("provider") or "openai_compatible")
            api_key_env = str(item.get("api_key_env") or "OPENAI_API_KEY")
            endpoint_env = str(item.get("endpoint_env") or "OPENAI_BASE_URL")
            available = _ready(provider, api_key_env, endpoint_env)
            self.register(
                ModelDescriptor(
                    id=model_id,
                    name=str(item.get("name") or model_id),
                    provider=provider,
                    modalities=tuple(item.get("modalities") or ("text", "image")),
                    native_streaming=bool(item.get("native_streaming", False)),
                    proactive=bool(item.get("proactive", False)),
                    interruptible=bool(item.get("interruptible", True)),
                    full_duplex=bool(item.get("full_duplex", False)),
                    max_images_per_call=int(item.get("max_images_per_call", 8)),
                    endpoint_env=endpoint_env,
                    api_key_env=api_key_env,
                    description=str(item.get("description") or ""),
                    available=available,
                    metadata={"planned": bool(item.get("planned")), "revision": str(item.get("revision") or model_id),
                              "host": urlsplit(os.getenv(endpoint_env, "")).hostname or
                                      ("generativelanguage.googleapis.com" if provider == "gemini_live"
                                       else "api.openai.com" if provider == "openai_compatible" else "")},
                )
            )

    def get(self, model_id: str) -> ModelDescriptor | None:
        return self._models.get(model_id)

    def list(self) -> list[dict[str, Any]]:
        result: list[dict[str, Any]] = []
        for desc in self._models.values():
            available = _ready(desc.provider, desc.api_key_env, desc.endpoint_env)
            item = desc.to_dict()
            item["available"] = available
            item["endpoint_configured"] = bool(os.getenv(desc.endpoint_env, "")) or desc.provider in {"mock", "prostream"}
            result.append(item)
        return result
