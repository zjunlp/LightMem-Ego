"""Resolve credentials only after validation, never put them in a session record."""
import os

from contracts.errors import HarnessError

LIVE_URL = "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"


def resolve_credentials(model, key, url):
    if model.provider in {"mock", "prostream"}:
        return {}
    live = model.provider == "gemini_live"
    default = LIVE_URL if live else "https://api.openai.com/v1"
    if model.provider == "qwen_vl":
        if not os.getenv(model.endpoint_env):
            raise HarnessError("Local VLM endpoint is not configured.", 422)
    endpoint = (os.getenv(model.endpoint_env) or default).rstrip("/")
    # Only the operator can configure extra destinations. A server key must
    # never follow a client-selected URL, even if that URL is allowlisted.
    if url and url.rstrip("/") != endpoint:
        allowed = {s.strip().rstrip("/") for s in os.getenv("LIGHTMEM_API_ENDPOINTS", "").split(",")}
        if live or not key or url.rstrip("/") not in allowed or not url.startswith("https://"):
            raise HarnessError("Endpoint not configured for this model.", 422)
        endpoint = url.rstrip("/")
    key = key or os.getenv(model.api_key_env)
    if not key and model.provider == "qwen_vl":
        key = "local"
    if not key or not key.strip():
        raise HarnessError(f"Provide a session API key or configure {model.api_key_env}.", 422)
    return {"api_key": key.strip(), "base_url": endpoint}
