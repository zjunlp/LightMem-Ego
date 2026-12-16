from __future__ import annotations

from typing import Any

from contracts.harness import QueryRequest, QueryResponse
from services.harness_service import HarnessService


class InteractionService:
    def __init__(self, harness_service: HarnessService) -> None:
        self.harness_service = harness_service

    async def query(
        self,
        session_id: str,
        *,
        question: str,
        mode: str = "auto",
        include_evidence: bool = True,
        max_evidence: int = 6,
    ) -> QueryResponse:
        harness = self.harness_service.get(session_id)
        if harness is None:
            raise KeyError(f"Active session '{session_id}' not found.")
        return await harness.query(
            QueryRequest(
                question=question,
                session_id=session_id,
                mode=mode,
                include_evidence=include_evidence,
                max_evidence=max_evidence,
            )
        )

    async def evaluate_proactive(self, session_id: str, *, hint: str = "") -> dict[str, Any]:
        harness = self.harness_service.get(session_id)
        if harness is None:
            raise KeyError(f"Active session '{session_id}' not found.")
        if not hasattr(harness, "evaluate_proactive"):
            raise NotImplementedError(f"Harness '{harness.capabilities().id}' does not support proactive evaluation.")
        return await harness.evaluate_proactive(hint=hint)
