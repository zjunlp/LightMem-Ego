from fastapi import APIRouter, Request


def build_health_router() -> APIRouter:
    router = APIRouter(prefix="/v2", tags=["platform-health"])

    @router.get("/health")
    async def health(request: Request):
        container = request.app.state.platform
        return {
            "status": "ok",
            "platform": "LightMem-Ego",
            "version": "0.2.0",
            "protocol_version": "1.0.0",
            "active_sessions": len(container.session_router.active_session_ids()),
            "registered_harnesses": [h["id"] for h in container.harness_service.list_available()],
        }

    @router.get("/capabilities")
    async def capabilities(request: Request):
        container = request.app.state.platform
        policy = container.settings.playground
        harnesses = container.harness_service.list_available()
        models = container.model_service.list_models()
        profiles = container.session_service.list_profiles()
        if policy.enabled:
            harnesses = [h for h in harnesses if policy.public_harness(container.harness_registry.get_capabilities(h["id"]))]
            allowed = policy.hosted_models
            models = [m for m in models if m["id"] in allowed or m["metadata"].get("planned")]
            for harness in harnesses:
                # Project the same per-harness policy used by session creation.
                permitted = policy.permitted_models(harness["id"])
                harness["metadata"]["model_ids"] = [
                    model["id"] for model in models if model["id"] in permitted
                ]
            for model in models:
                model["metadata"].pop("host", None)
            profiles = [p for p in profiles if p.get("model") in policy.permitted_models(p.get("harness")) and
                        any(h["id"] == p.get("harness") for h in harnesses)]
        return {
            "status": "ok",
            "protocol_version": "1.0.0",
            "harnesses": harnesses,
            "models": models,
            "transports": container.source_registry.list_transports(),
            "devices": container.source_registry.list_device_templates(),
            "profiles": profiles,
            "public_playground": policy.enabled,
            "default_profile": next((p["id"] for p in profiles if p["id"] == container.settings.default_profile), None),
        }

    return router
