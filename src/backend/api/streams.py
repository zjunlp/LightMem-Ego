from __future__ import annotations

import base64
import json
from typing import Any

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from ingress.normalization import normalize_observation_payload
from ingress.sources.http_audio import ingest_http_audio
from ingress.sources.http_frames import ingest_http_frame
from ingress.sources.text_events import ingest_text_event


class ObservationBody(BaseModel):
    schema_version: str = "1.0"
    source_id: str = "web_client"
    stream_id: str = "text/user"
    modality: str = "text"
    sequence_id: int = 0
    source_timestamp_ns: int | None = None
    clock_id: str = "device_monotonic"
    encoding: str = "utf-8"
    payload_ref: str = ""
    payload_text: str | None = None
    payload_base64: str | None = None
    duration_ns: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class TextObservationBody(BaseModel):
    text: str
    source_id: str = "web_client"
    stream_id: str = "text/user"
    sequence_id: int = 0
    source_timestamp_ns: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


def build_streams_router() -> APIRouter:
    router = APIRouter(prefix="/v2/sessions/{session_id}", tags=["streams"])

    @router.post("/observations")
    async def ingest_observation(session_id: str, body: ObservationBody, request: Request):
        container = request.app.state.platform
        raw_bytes = base64.b64decode(body.payload_base64) if body.payload_base64 else None
        obs = normalize_observation_payload(
            session_id=session_id,
            schema_version=body.schema_version,
            source_id=body.source_id,
            stream_id=body.stream_id,
            modality=body.modality,
            sequence_id=body.sequence_id,
            source_timestamp_ns=body.source_timestamp_ns,
            clock_id=body.clock_id,
            encoding=body.encoding,
            payload_ref=body.payload_ref,
            payload_bytes=raw_bytes,
            payload_text=body.payload_text,
            duration_ns=body.duration_ns,
            metadata=body.metadata,
        )
        ack = await container.ingress_gateway.ingest(obs)
        if not ack.accepted and ack.status == "rejected_invalid":
            raise HTTPException(status_code=422, detail=ack.to_dict())
        if not ack.accepted and ack.status == "rejected_closed":
            raise HTTPException(status_code=404, detail=ack.to_dict())
        return {"status": "ok", "ack": ack.to_dict(), "payload_ref": obs.payload_ref}

    @router.post("/frames")
    async def ingest_frame(
        session_id: str,
        request: Request,
        frame: UploadFile = File(...),
        sequence_id: int = Form(0),
        source_id: str = Form("web_camera"),
        stream_id: str = Form("camera/ego"),
        source_timestamp_ns: int | None = Form(None),
        caption: str | None = Form(None),
        metadata_json: str | None = Form(None),
    ):
        container = request.app.state.platform
        data = await frame.read()
        meta: dict[str, Any] = {}
        if metadata_json:
            try:
                parsed = json.loads(metadata_json)
                if isinstance(parsed, dict):
                    meta.update(parsed)
            except Exception:
                pass
        if caption:
            meta["caption"] = caption
        ext = "jpeg"
        if frame.filename and "." in frame.filename:
            ext = frame.filename.rsplit(".", 1)[-1].lower()
        ack = await ingest_http_frame(
            container.ingress_gateway,
            session_id=session_id,
            frame_bytes=data,
            sequence_id=sequence_id,
            source_id=source_id,
            stream_id=stream_id,
            source_timestamp_ns=source_timestamp_ns,
            encoding=ext,
            metadata=meta,
        )
        if not ack.accepted and ack.status == "rejected_closed":
            raise HTTPException(status_code=404, detail=ack.to_dict())
        if not ack.accepted and ack.status == "rejected_invalid":
            raise HTTPException(status_code=422, detail=ack.to_dict())
        return {"status": "ok", "ack": ack.to_dict()}

    @router.post("/audio")
    async def ingest_audio(
        session_id: str,
        request: Request,
        audio: UploadFile = File(...),
        sequence_id: int = Form(0),
        source_id: str = Form("web_microphone"),
        stream_id: str = Form("audio/microphone"),
        source_timestamp_ns: int | None = Form(None),
        duration_ns: int | None = Form(None),
    ):
        container = request.app.state.platform
        data = await audio.read()
        ext = "wav"
        if audio.filename and "." in audio.filename:
            ext = audio.filename.rsplit(".", 1)[-1].lower()
        ack = await ingest_http_audio(
            container.ingress_gateway,
            session_id=session_id,
            audio_bytes=data,
            sequence_id=sequence_id,
            source_id=source_id,
            stream_id=stream_id,
            source_timestamp_ns=source_timestamp_ns,
            duration_ns=duration_ns,
            encoding=ext,
        )
        if not ack.accepted and ack.status == "rejected_closed":
            raise HTTPException(status_code=404, detail=ack.to_dict())
        if not ack.accepted and ack.status == "rejected_invalid":
            raise HTTPException(status_code=422, detail=ack.to_dict())
        return {"status": "ok", "ack": ack.to_dict()}

    @router.post("/text")
    async def ingest_text(session_id: str, body: TextObservationBody, request: Request):
        container = request.app.state.platform
        ack = await ingest_text_event(
            container.ingress_gateway,
            session_id=session_id,
            text=body.text,
            sequence_id=body.sequence_id,
            source_id=body.source_id,
            stream_id=body.stream_id,
            source_timestamp_ns=body.source_timestamp_ns,
            metadata=body.metadata,
        )
        if not ack.accepted and ack.status == "rejected_closed":
            raise HTTPException(status_code=404, detail=ack.to_dict())
        return {"status": "ok", "ack": ack.to_dict()}

    @router.get("/stream/metrics")
    async def stream_metrics(session_id: str, request: Request):
        container = request.app.state.platform
        harness = container.harness_service.get(session_id)
        return {
            "status": "ok",
            "ingress": container.ingress_gateway.session_metrics(session_id),
            "runtime": harness.runtime_snapshot() if harness else None,
        }

    @router.get("/media/{payload_ref:path}")
    async def get_media(session_id: str, payload_ref: str, request: Request):
        container = request.app.state.platform
        path = container.media_service.resolve_session_media(session_id, payload_ref)
        if not path:
            raise HTTPException(status_code=404, detail="Media file not found.")
        return FileResponse(path)

    return router
