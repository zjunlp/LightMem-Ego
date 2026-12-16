from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field


class QueryBody(BaseModel):
    question: str = Field(min_length=1, max_length=16384)
    mode: str = "auto"
    include_evidence: bool = True
    max_evidence: int = Field(6, ge=1, le=64)


class ProactiveTickBody(BaseModel):
    hint: str = ""


def build_interactions_router() -> APIRouter:
    router = APIRouter(prefix="/v2/sessions/{session_id}", tags=["interactions"])

    @router.post("/query")
    async def query_session(session_id: str, body: QueryBody, request: Request):
        container = request.app.state.platform
        try:
            resp = await container.interaction_service.query(
                session_id,
                question=body.question,
                mode=body.mode,
                include_evidence=body.include_evidence,
                max_evidence=body.max_evidence,
            )
            return {"status": "ok", **resp.to_dict()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @router.post("/proactive/tick")
    async def proactive_tick(session_id: str, body: ProactiveTickBody, request: Request):
        container = request.app.state.platform
        try:
            result = await container.interaction_service.evaluate_proactive(session_id, hint=body.hint)
            return {"status": "ok", **result}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except NotImplementedError as exc:
            raise HTTPException(status_code=501, detail=str(exc)) from exc

    return router
