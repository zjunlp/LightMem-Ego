from __future__ import annotations

from dataclasses import dataclass, field

from .harness_registry import HarnessRegistry
from .model_registry import ModelRegistry
from .source_registry import SourceRegistry


@dataclass
class CompatibilityReport:
    compatible: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return {
            "compatible": self.compatible,
            "errors": list(self.errors),
            "warnings": list(self.warnings),
        }


class CompatibilityValidator:
    """Validates Harness x Model x Transport x Device compatibility prior to Session creation."""

    def __init__(
        self,
        harnesses: HarnessRegistry,
        models: ModelRegistry,
        sources: SourceRegistry,
    ) -> None:
        self.harnesses = harnesses
        self.models = models
        self.sources = sources

    def validate(
        self,
        *,
        harness_id: str,
        model_id: str,
        transport_id: str,
        device_type: str = "browser",
        proactive_requested: bool = False,
    ) -> CompatibilityReport:
        errors: list[str] = []
        warnings: list[str] = []

        harness = self.harnesses.get_capabilities(harness_id)
        if harness is None:
            errors.append(f"Unknown harness '{harness_id}'.")

        model = self.models.get(model_id)
        if model is None:
            errors.append(f"Unknown model '{model_id}'.")

        transport = self.sources.get_transport(transport_id)
        if transport is None:
            errors.append(f"Unknown transport '{transport_id}'.")

        if harness and transport and transport_id not in harness.supported_transports:
            errors.append(
                f"Harness '{harness_id}' does not support transport '{transport_id}' "
                f"(supported: {', '.join(harness.supported_transports)})."
            )

        if harness and proactive_requested and not harness.supports_proactive:
            errors.append(f"Harness '{harness_id}' does not support proactive mode.")

        device_tpl = self.sources.get_device_template(device_type)
        if device_tpl and transport_id not in (device_tpl.get("supported_transports") or []):
            warnings.append(
                f"Device '{device_type}' does not list '{transport_id}' in its primary transports."
            )

        if harness and model:
            if model.metadata.get("planned"):
                errors.append("This model has not been deployed yet.")
            if harness.metadata.get("native_streaming") and not model.native_streaming:
                errors.append("The selected model does not support native streaming input.")
            if model.provider == "qwen_vl" and not model.available:
                errors.append("Local VLM endpoint is not configured.")
            providers = harness.metadata.get("providers", ("mock", "openai_compatible", "qwen_vl"))
            if model.provider not in providers:
                errors.append(f"Provider '{model.provider}' is incompatible with '{harness_id}'.")
            overlap = set(harness.modalities) & set(model.modalities)
            if not overlap:
                errors.append(
                    f"No overlapping modalities between harness '{harness_id}' and model '{model_id}'."
                )
            if model.provider != "mock" and not model.available:
                warnings.append(
                    f"Model '{model_id}' API key env ({model.api_key_env}) is not currently set."
                )

        return CompatibilityReport(compatible=len(errors) == 0, errors=errors, warnings=warnings)
