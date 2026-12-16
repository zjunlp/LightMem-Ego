"""Session-local query overrides. No changes to worker process environment."""
import asyncio
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any


@dataclass
class _QueryResources:
    engine_cache: Any = None
    client: Any = None


@dataclass(frozen=True)
class QueryModel:
    """One immutable credential set per runtime. The runtime serializes queries."""

    name: str
    api_key: str = field(repr=False)
    base_url: str
    local: bool = False
    _resources: _QueryResources = field(default_factory=_QueryResources, init=False, repr=False, compare=False)

    @property
    def engine_cache(self):
        if self._resources.engine_cache is None:
            from .query.query_cache import SessionEngineCache

            self._resources.engine_cache = SessionEngineCache(max_sessions=1)
        return self._resources.engine_cache

    def answer_client(self, factory, retries):
        if self._resources.client is None:
            self._resources.client = factory(
                model_name=self.name, provider="openai", fps=1, max_retries=retries,
                api_key=self.api_key, base_url=self.base_url, local_mode=self.local, session_scoped=True,
            )
        return self._resources.client

    async def close(self):
        resources = self._resources
        cache, resources.engine_cache = resources.engine_cache, None
        model = getattr(resources.client, "model", None)
        resources.client = None
        try:
            if cache is not None:
                await asyncio.to_thread(cache.clear)
        finally:
            try:
                if sync := getattr(model, "sync_client", None):
                    sync.close()
            finally:
                if client := getattr(model, "async_client", None):
                    await client.close()


query_model: ContextVar[QueryModel | None] = ContextVar("em2mem_query_model", default=None)


def model_name() -> str | None:
    profile = query_model.get()
    return profile.name if profile else None
