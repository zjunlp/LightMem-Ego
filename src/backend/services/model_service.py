from __future__ import annotations

from typing import Any

from registries.compatibility import CompatibilityValidator
from registries.model_registry import ModelRegistry


class ModelService:
    def __init__(self, registry: ModelRegistry, compatibility: CompatibilityValidator) -> None:
        self.registry = registry
        self.compatibility = compatibility

    def list_models(self) -> list[dict[str, Any]]:
        return self.registry.list()

    def check_compatibility(
        self,
        *,
        harness_id: str,
        model_id: str,
        transport_id: str,
        device_type: str = "browser",
        proactive_requested: bool = False,
    ) -> dict[str, Any]:
        return self.compatibility.validate(
            harness_id=harness_id,
            model_id=model_id,
            transport_id=transport_id,
            device_type=device_type,
            proactive_requested=proactive_requested,
        ).to_dict()
