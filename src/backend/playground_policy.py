"""Operator-controlled public catalog and quotas shared by discovery and creation."""
import os
from dataclasses import dataclass


@dataclass(frozen=True)
class PlaygroundPolicy:
    enabled: bool
    hosted_models: frozenset[str]
    excluded_models: dict[str, frozenset[str]]
    max_sessions: int
    sessions_per_browser: int
    idle_seconds: int
    queries_per_minute: tuple[int, int]
    observations_per_minute: tuple[int, int]

    @classmethod
    def load(cls, config):
        def positive(value):
            if type(value) is not int or value <= 0:
                raise ValueError("Playground limits must be positive integers")
            return value

        def quota(name, default):
            browser, total = config.get(name, default)
            return positive(browser), positive(total)

        hosted = config.get("hosted_models", [])
        if "LIGHTMEM_HOSTED_MODELS" in os.environ:
            hosted = os.environ["LIGHTMEM_HOSTED_MODELS"].split(",")
        return cls(
            enabled=os.getenv("LIGHTMEM_PUBLIC_PLAYGROUND") == "1",
            hosted_models=frozenset(item.strip() for item in hosted if item.strip()),
            excluded_models={k: frozenset(v) for k, v in config.get("excluded_models", {}).items()},
            max_sessions=positive(config.get("max_sessions", 24)),
            sessions_per_browser=positive(config.get("sessions_per_browser", 3)),
            idle_seconds=positive(config.get("idle_seconds", 1800)),
            queries_per_minute=quota("queries_per_minute", (12, 60)),
            observations_per_minute=quota("observations_per_minute", (330, 1200)),
        )

    def permitted_models(self, harness_id):
        return self.hosted_models.difference(self.excluded_models.get(harness_id, ()))

    @staticmethod
    def public_harness(harness):
        # The real automotive plugin must stay private even with public model access.
        return harness.id in {"em2mem_online", "streamharness", "api_stream"} or (
            harness.id == "streamharness_auto" and harness.metadata.get("simulation") is True
        )
