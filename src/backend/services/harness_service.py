from __future__ import annotations

import asyncio
import logging
from typing import Any

from contracts.harness import Harness
from registries.harness_registry import HarnessRegistry
from services.event_service import EventService


class HarnessService:
    """Manages active Harness instances and pumps their event iterators into EventService."""

    def __init__(self, registry: HarnessRegistry, event_service: EventService) -> None:
        self.registry = registry
        self.event_service = event_service
        self._instances: dict[str, Harness] = {}
        self._event_pumps: dict[str, asyncio.Task[None]] = {}

    def list_available(self) -> list[dict[str, Any]]:
        return self.registry.list()

    async def start_instance(self, session_id: str, harness_id: str, config: dict[str, Any]) -> Harness:
        harness = self.registry.create(harness_id, config)
        await harness.start()
        self._instances[session_id] = harness
        self._event_pumps[session_id] = asyncio.create_task(self._pump_events(session_id, harness))
        return harness

    async def _pump_events(self, session_id: str, harness: Harness) -> None:
        try:
            async for event in harness.events():
                await self.event_service.publish(event)
        except asyncio.CancelledError:
            pass
        except Exception:
            logging.getLogger(__name__).exception("Event pump failed for %s", session_id)

    def get(self, session_id: str) -> Harness | None:
        return self._instances.get(session_id)

    async def stop_instance(self, session_id: str) -> None:
        harness = self._instances.pop(session_id, None)
        pump = self._event_pumps.pop(session_id, None)
        if harness is not None:
            try:
                await harness.stop()
            finally:
                if pump is not None:
                    try:
                        await asyncio.wait_for(pump, 1)
                    except (asyncio.CancelledError, asyncio.TimeoutError):
                        pump.cancel()
        elif pump is not None:
            pump.cancel()
