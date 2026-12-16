from __future__ import annotations

import time
from typing import Any

from contracts.harness import IngestResult
from contracts.source import Observation
from storage.media_store import MediaStore
from .metrics import IngressMetrics
from .session_router import SessionRouter
from .validator import ObservationValidationError, ObservationValidator


class IngressGateway:
    """Common media/event ingestion gateway: validates, optionally stores payload, and routes directly to bound Harness."""

    def __init__(
        self,
        router: SessionRouter,
        validator: ObservationValidator,
        metrics: IngressMetrics,
        media_store: MediaStore,
    ) -> None:
        self.router = router
        self.validator = validator
        self.metrics = metrics
        self.media_store = media_store

    async def ingest(self, observation: Observation, *, persist_media: bool = True) -> IngestResult:
        t0 = time.perf_counter()
        try:
            self.validator.validate(observation)
        except ObservationValidationError as exc:
            result = IngestResult(
                accepted=False,
                status="rejected_invalid",
                session_id=observation.session_id,
                stream_id=observation.stream_id,
                sequence_id=observation.sequence_id,
                reason=str(exc),
            )
            self.metrics.record(observation.session_id, accepted=False, status=result.status, num_bytes=0, latency_ms=0.0)
            return result

        harness = self.router.resolve(observation.session_id)
        if harness is None:
            result = IngestResult(
                accepted=False,
                status="rejected_closed",
                session_id=observation.session_id,
                stream_id=observation.stream_id,
                sequence_id=observation.sequence_id,
                reason=f"Session '{observation.session_id}' is not bound to an active harness.",
            )
            self.metrics.record(observation.session_id, accepted=False, status=result.status, num_bytes=0, latency_ms=0.0)
            return result

        if not self.router.accepts(observation.session_id, observation.modality):
            return IngestResult(False, "rejected_invalid", observation.session_id, observation.stream_id,
                                observation.sequence_id, reason="Unsupported modality for this session.")
        num_bytes = len(observation.payload_bytes or b"") + len((observation.payload_text or "").encode("utf-8"))
        if persist_media and getattr(harness, "persist_ingress_media", True) and observation.payload_bytes and not observation.payload_ref:
            ext = (observation.encoding or "bin").lower()
            subdir = "frames" if observation.modality == "image" else "audio" if observation.modality == "audio" else "media"
            observation.payload_ref = self.media_store.save_bytes(observation.session_id, subdir, ext, observation.payload_bytes)

        result = await harness.ingest(observation)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.record(
            observation.session_id,
            accepted=result.accepted,
            status=result.status,
            num_bytes=num_bytes,
            latency_ms=latency_ms,
        )
        return result

    def session_metrics(self, session_id: str) -> dict[str, Any]:
        return self.metrics.for_session(session_id)
