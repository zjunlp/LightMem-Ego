"""Browser ownership for an explicitly enabled public, single-process Playground."""
import asyncio
from collections import Counter, deque
import hashlib
import logging
import secrets
import time

from fastapi import HTTPException
from starlette.requests import HTTPConnection

COOKIE = "__Host-ego-visitor"
logger = logging.getLogger(__name__)


def owner_id(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


class VisitorSessions:
    def __init__(self, platform):
        self.platform = platform
        self.policy = platform.settings.playground
        self.touched = {}
        self.pending = Counter()
        self.usage = {"queries": deque(), "observations": deque()}

    def charge(self, owner, bucket, per_browser, total):
        # Single-process sliding windows, bounded by the deployment limits.
        events = self.usage[bucket]
        now = time.monotonic()
        while events and events[0][0] <= now - 60:
            events.popleft()
        if len(events) >= total or sum(user == owner for _, user in events) >= per_browser:
            raise HTTPException(429, "Playground rate limit reached. Please wait a minute.")
        events.append((now, owner))

    async def authorize(self, connection: HTTPConnection):
        token = connection.cookies.get(COOKIE, '')
        sid = connection.path_params.get('session_id')
        if not sid:
            return
        if not token or not self.platform.session_store.is_owner(sid, owner_id(token)):
            raise HTTPException(404, "Unknown session.")
        if connection.scope.get("method") == "POST":
            path = connection.url.path
            if path.endswith(("/query", "/proactive/tick")):
                self.charge(owner_id(token), "queries", *self.policy.queries_per_minute)
            elif path.endswith(("/frames", "/chunks", "/observations", "/text", "/audio")):
                self.charge(owner_id(token), "observations", *self.policy.observations_per_minute)
        if sid in self.touched:
            self.touched[sid] = time.monotonic()

    async def create(self, request, response, body):
        token = request.cookies.get(COOKIE) or secrets.token_urlsafe(32)
        owner = owner_id(token)
        if sum(self.pending.values()) + len(self.touched) >= self.policy.max_sessions:
            raise HTTPException(429, "Playground is busy. Try again later.")
        active = sum(self.platform.session_store.is_owner(sid, owner) for sid in self.touched)
        if self.pending[owner] + active >= self.policy.sessions_per_browser:
            raise HTTPException(429, "Stop an active session before starting another.")
        if body.device_id or body.base_url is not None or body.api_key is not None:
            raise HTTPException(403, "Only server-managed connections are allowed.")
        harness = self.platform.harness_registry.get_capabilities(body.harness_id)
        if not harness or not self.policy.public_harness(harness):
            raise HTTPException(403, "Harness unavailable in public Playground.")
        model = self.platform.model_registry.get(body.model_id or harness.default_model)
        if not model or model.id not in self.policy.permitted_models(harness.id) or not model.available or model.metadata.get("planned"):
            raise HTTPException(403, "This model is not deployed in the Playground.")
        if set(body.runtime) - {"memory", "proactive"} or not all(type(v) is bool for v in body.runtime.values()):
            raise HTTPException(422, "Unsupported runtime settings.")
        if body.profile_id or body.device_type not in (None, "browser", "rokid"):
            raise HTTPException(422, "Use explicit Playground settings.")
        if body.capture:
            fps = body.capture.get("target_fps")
            if type(fps) not in (int, float) or not 0.2 <= fps <= 5:
                raise HTTPException(422, "Invalid frame rate.")
            body.capture = {"target_fps": fps}
        self.pending[owner] += 1
        try:
            session = await self.platform.session_service.create_session(**body.model_dump())
            sid = session["session_id"]
            try:
                self.platform.session_store.assign_owner(sid, owner)
            except Exception:
                await self.platform.session_service.stop_session(sid)
                raise
            self.touched[sid] = time.monotonic()
            response.set_cookie(COOKIE, token, secure=True, httponly=True, samesite="strict", path="/")
            return session
        finally:
            self.pending[owner] -= 1
            if not self.pending[owner]:
                del self.pending[owner]

    async def expire_idle(self):
        while True:
            await asyncio.sleep(60)
            for sid in list(self.touched):
                if time.monotonic() - self.touched.get(sid, 0) < self.policy.idle_seconds:
                    continue
                try:
                    await self.platform.session_service.stop_session(sid)
                except Exception:
                    logger.exception("Could not close idle session")
                finally:
                    self.touched.pop(sid, None)
