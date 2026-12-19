import asyncio
from collections.abc import AsyncIterator

from contracts.event import AgentEvent


class RuntimeEvents:
    """One bounded producer channel per runtime, drained by the platform event pump."""

    def __init__(self, session_id: str, source: str):
        self.session_id = session_id
        self.source = source
        self._events: asyncio.Queue[AgentEvent | None] = asyncio.Queue(maxsize=128)

    async def emit(self, kind: str, *, transient: bool = False, **payload):
        await self._events.put(AgentEvent(self.session_id, kind, payload, source=self.source, transient=transient))

    async def events(self) -> AsyncIterator[AgentEvent]:
        while (event := await self._events.get()) is not None:
            yield event

    async def finish(self):
        await self.emit("stream.status", status="stopped")
        await self._events.put(None)
