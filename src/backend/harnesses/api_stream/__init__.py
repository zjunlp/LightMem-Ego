"""Direct model APIs implement the platform Harness contract without a memory engine."""
import asyncio
from dataclasses import replace
import time

from contracts.capabilities import HarnessCapabilities
from contracts.errors import HarnessError
from contracts.harness import IngestResult, QueryResponse
from harnesses.events import RuntimeEvents
from .gemini import GeminiLive
from .openai import ChatStream


def capabilities():
    return HarnessCapabilities(
        id="api_stream", name="Streaming API", version="1.0.0",
        description="Native real-time multimodal model sessions.",
        modalities=("text", "image", "audio"), supports_memory_read=False,
        default_model="gemini-3.1-flash-live-preview",
        metadata={"providers": ["gemini_live"], "native_streaming": True},
    )


class ApiStreamHarness(RuntimeEvents):
    descriptor = staticmethod(capabilities)
    persist_ingress_media = False

    def __init__(self, config):
        super().__init__(config["session_id"], self.descriptor().id)
        if config["model_provider"] not in self.descriptor().metadata["providers"]:
            raise HarnessError("Incompatible model provider.", 422)
        self.live = config["model_provider"] == "gemini_live"
        self.model = config["model_id"]
        self.modalities = tuple(config["modalities"])
        self.provider = (GeminiLive if self.live else ChatStream)(config)
        self.lock = asyncio.Lock()
        self.running = False
        self.turn = None
        self.sequences = {}
        self.observations = self.queries = 0

    def capabilities(self):
        return replace(self.descriptor(), modalities=self.modalities, default_model=self.model,
                       metadata={"native_streaming": self.live, "full_duplex": False})

    async def start(self):
        try:
            await self.provider.start()
        except BaseException as exc:
            await self.provider.close()
            if not isinstance(exc, Exception):
                raise
            raise HarnessError("Could not open streaming API. The hosted model is unavailable.") from None
        self.running = True
        await self.emit("stream.status", status="started", model_id=self.model)

    async def ingest(self, obs):
        def ack(status, reason=""):
            return IngestResult(status == "accepted", status, self.session_id, obs.stream_id,
                                obs.sequence_id, reason=reason)
        if not self.running:
            return ack("rejected_closed")
        if self.lock.locked():
            return ack("backpressure", "A turn is in progress. Retry after completion.")
        stream = obs.source_id, obs.stream_id, obs.modality
        if obs.sequence_id <= self.sequences.get(stream, -1):
            return ack("outdated_dropped", "Duplicate or out-of-order sequence.")
        images = {"jpg", "jpeg"} if self.live else {"jpg", "jpeg", "png", "webp"}
        if obs.modality == "image" and obs.encoding not in images:
            return ack("rejected_invalid", "Unsupported image encoding. Use JPEG.")
        if obs.modality == "audio" and obs.encoding not in {"pcm", "wav"}:
            return ack("rejected_invalid", "Expected 16 kHz mono PCM16 or WAV.")
        async with self.lock:
            try:
                await asyncio.wait_for(self.provider.observe(obs), 10)
            except HarnessError as exc:
                return ack("rejected_invalid", str(exc))
            except Exception:
                self.running = False
                await self.provider.close()
                await self.emit("stream.status", status="disconnected")
                return ack("rejected_closed", "Upstream disconnected.")
            self.sequences[stream] = obs.sequence_id
            self.observations += 1
        return ack("accepted")

    async def _answer(self, question):
        parts = []
        async for text in self.provider.answer(question):
            parts.append(text)
            await self.emit("agent.response.delta", text=text)
        if not parts:
            raise HarnessError("The provider returned no answer.")
        return "".join(parts)

    async def query(self, request):
        if not self.running:
            raise HarnessError("Start a new session.", 409)
        if self.lock.locked():
            raise HarnessError("Another turn is in progress.", 409)
        async with self.lock:
            start = time.monotonic()
            self.turn = asyncio.create_task(self._answer(request.question))
            try:
                answer = await asyncio.wait_for(self.turn, 90)
            except (Exception, asyncio.CancelledError) as exc:
                stopping = not self.running
                if self.live and self.running:
                    self.running = False
                    await self.provider.close()
                if isinstance(exc, asyncio.CancelledError) and not stopping:
                    raise
                await self.emit("stream.status", status="disconnected" if not self.running else "query_failed")
                if isinstance(exc, HarnessError):
                    raise
                raise HarnessError("Streaming request failed. Please retry later.") from None
            finally:
                self.turn = None
            self.queries += 1
            response = QueryResponse(answer, self.session_id, model_used=self.model,
                                     latency_ms=(time.monotonic() - start) * 1000,
                                     metadata={"native_streaming": self.live})
            await self.emit("agent.response", question=request.question, **response.to_dict())
            return response

    async def stop(self):
        self.running = False
        if self.turn:
            self.turn.cancel()
        async with self.lock:
            await self.provider.close()
            await self.finish()

    def runtime_snapshot(self):
        return {"running": self.running, "model_id": self.model, "native_streaming": self.live,
                "observations_received": self.observations, "queries_answered": self.queries}


class WindowedChat(ApiStreamHarness):
    """Optional private chat baseline. Only the output is streamed."""

    @staticmethod
    def descriptor():
        return HarnessCapabilities(
            id="api_chat", name="Windowed Chat", version="1.0.0",
            modalities=("text", "image"), supports_memory_read=False,
            metadata={"providers": ["openai_compatible"], "native_streaming": False},
        )
