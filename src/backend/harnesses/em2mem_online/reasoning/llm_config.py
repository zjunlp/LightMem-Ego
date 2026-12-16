from __future__ import annotations

import os
from typing import Any

from config_values import first_value, env_bool
from config_values import env_int as _env_int
from harnesses.em2mem_online.model_policy import worker_model, DEFAULT_MODEL
from harnesses.em2mem_online.model_context import query_model


def chat_response_text(response: Any) -> str:
    """Read SDK objects and JSON/string responses from compatible gateways."""
    import json
    if isinstance(response, str):
        try:
            decoded = json.loads(response)
        except (ValueError, TypeError):
            return response
        if isinstance(decoded, dict) and ("choices" in decoded or "output_text" in decoded):
            return chat_response_text(decoded)
        return response
    choices = response.get("choices") if isinstance(response, dict) else getattr(response, "choices", None)
    if choices:
        first = choices[0]
        message = first.get("message", {}) if isinstance(first, dict) else first.message
        content = message.get("content") if isinstance(message, dict) else getattr(message, "content", None)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    output = response.get("output_text") if isinstance(response, dict) else getattr(response, "output_text", None)
    if isinstance(output, str):
        return output
    raise ValueError("Model response contains no readable message text")


LOCAL_QWEN_PROFILE = "local-qwen35"


def local_llm_enabled() -> bool:
    return env_bool("EM2MEM_LOCAL_LLM_ENABLED")


def reasoning_options(model: str, local: bool | None = None) -> dict[str, str]:
    """Omit unsupported parameters instead of retrying each image request."""
    if local is None:
        local = local_llm_enabled()
    if local:
        return {}
    family = model.lower().rsplit("/", 1)[-1]
    if family.startswith(("gpt-4.", "gpt-4o", "gpt-4-", "gpt-3.5")):
        return {}
    effort = "none"
    if not env_bool("EM2MEM_OPENAI_DISABLE_REASONING", True):
        value = first_value("EM2MEM_CHAT_REASONING_EFFORT", "EM2MEM_OPENAI_REASONING_EFFORT", default="none")
        if value.lower() in {"minimal", "low", "medium", "high", "xhigh"}:
            effort = value.lower()
    return {"reasoning_effort": effort}


def local_chat_request_kwargs(enabled: bool | None = None) -> dict[str, Any]:
    """Return OpenAI SDK kwargs needed by the local Qwen chat template."""
    if enabled is None:
        enabled = local_llm_enabled()
    if not enabled:
        return {}
    if not env_bool("EM2MEM_LOCAL_LLM_NON_THINKING", True):
        return {}
    return {
        "max_tokens": _env_int("EM2MEM_LOCAL_LLM_MAX_TOKENS", 4096),
        "extra_body": {
            "chat_template_kwargs": {
                "enable_thinking": False,
            }
        }
    }


def merge_local_chat_request_kwargs(kwargs: dict[str, Any], enabled: bool | None = None) -> dict[str, Any]:
    merged = dict(kwargs)
    local_kwargs = local_chat_request_kwargs(enabled=enabled)
    if not local_kwargs:
        return merged

    if "max_tokens" not in merged and "max_completion_tokens" not in merged:
        merged["max_tokens"] = local_kwargs["max_tokens"]
    local_extra = dict(local_kwargs.get("extra_body") or {})
    existing_extra = dict(merged.get("extra_body") or {})
    local_template = dict(local_extra.get("chat_template_kwargs") or {})
    existing_template = dict(existing_extra.get("chat_template_kwargs") or {})
    existing_template.update(local_template)
    existing_extra.update(local_extra)
    existing_extra["chat_template_kwargs"] = existing_template
    merged["extra_body"] = existing_extra
    return merged


def local_cache_namespace() -> str:
    if not local_llm_enabled():
        return ""
    value = os.getenv("EM2MEM_LOCAL_LLM_CACHE_NAMESPACE", "local_qwen35")
    return value.strip().replace("-", "_")


def external_openai_api_key() -> str | None:
    if profile := query_model.get():
        return profile.api_key
    return first_value("EM2MEM_EXTERNAL_OPENAI_API_KEY", "OPENAI_API_KEY")


def external_openai_base_url() -> str | None:
    if profile := query_model.get():
        return profile.base_url
    return first_value("EM2MEM_EXTERNAL_OPENAI_BASE_URL", "OPENAI_BASE_URL", "OPENAI_API_BASE")


def external_openai_model() -> str:
    return worker_model("external", DEFAULT_MODEL)


def local_openai_api_key() -> str:
    return os.getenv("EM2MEM_LOCAL_LLM_API_KEY", "local-qwen35")


def local_openai_base_url() -> str:
    if endpoint := first_value("EM2MEM_LOCAL_LLM_BASE_URL"):
        return endpoint
    host = os.getenv("EM2MEM_LOCAL_LLM_HOST", "127.0.0.1")
    port = os.getenv("EM2MEM_LOCAL_LLM_PORT", "18100")
    return f"http://{host}:{port}/v1"


def answer_openai_client_kwargs() -> dict[str, Any]:
    """Route answer clients with the same local/remote choice as their profile."""
    if profile := query_model.get():
        return {"api_key": profile.api_key, "base_url": profile.base_url, "local_mode": profile.local, "session_scoped": True}
    local = local_llm_enabled()
    return {
        "api_key": local_openai_api_key() if local else external_openai_api_key(),
        "base_url": local_openai_base_url() if local else external_openai_base_url(),
        "local_mode": local,
    }
