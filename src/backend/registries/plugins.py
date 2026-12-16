"""Deployment-controlled loading of installed Python Harness extensions."""
from importlib.metadata import entry_points

from contracts.capabilities import HarnessCapabilities
from .harness_registry import HarnessRegistry


def register_plugins(registry: HarnessRegistry, allowlist: str) -> None:
    enabled = {name.strip() for name in allowlist.split(",") if name.strip()}
    if not enabled:
        return

    installed = entry_points(group="lightmem_ego.harnesses")
    for name in sorted(enabled):
        candidates = [ep for ep in installed if ep.name == name]
        if registry.has(name) or len(candidates) != 1:
            raise ValueError(f"Expected one unique installed Harness entry point for {name!r}")
        capabilities, factory = candidates[0].load()()
        if not isinstance(capabilities, HarnessCapabilities) or capabilities.id != name or not callable(factory):
            raise ValueError(f"Invalid Harness registration for {name!r}")
        registry.register(capabilities, factory)
