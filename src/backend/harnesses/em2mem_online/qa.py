"""Route user turns through EM²Mem retrieval and preserve its evidence and QA history."""
import time
from itertools import islice

from contracts.errors import HarnessError
from contracts.harness import QueryResponse
from harnesses.em2mem_online.reasoning.qa_history import append_qa_history
from .model_context import query_model


class AnswerDeltas:
    """Forward the first visible token immediately, then coalesce tiny SDK chunks."""

    def __init__(self, send):
        self.send = send
        self.buffer = []
        self.last_sent = None
        self.reset = False

    def __call__(self, event):
        if event.get("reset_answer") or event.get("type") == "error":
            self.buffer.clear()
            if self.last_sent is not None:
                self.send("", True)
            self.last_sent = None
            self.reset = True
        if event.get("type") != "delta" or event.get("stage") != "answer":
            return
        text = event.get("delta")
        if not text or (self.last_sent is None and not text.strip()):
            return
        self.buffer.append(text)
        if self.last_sent is None or time.monotonic() - self.last_sent >= 0.04:
            self.flush()

    def flush(self):
        if self.buffer:
            self.send("".join(self.buffer), self.reset)
            self.buffer.clear()
            self.last_sent = time.monotonic()
            self.reset = False


def ask(pipeline, records, model, request, send_delta=None):
    start = time.monotonic()
    token = query_model.set(model)
    try:
        if model is None:
            # Explicit offline fixtures only. Production never falls back to this branch.
            evidence = [m.to_dict() for m in islice(records.records(limit=request.max_evidence), request.max_evidence)]
            result = {"answer": "\n".join(m["content"] for m in evidence) or "No observations.",
                      "retrieval_mode": "mock"}
        else:
            from harnesses.em2mem_online.query import query_session
            preview = AnswerDeltas(send_delta) if send_delta else None
            result = query_session(
                stream_handler=preview,
                session_id=pipeline.sid, sessions_root=pipeline.directory.parent,
                question=request.question, retrieval_mode=request.mode,
                top_k=request.max_evidence, final_evidence_k=request.max_evidence,
                max_image_evidence=request.max_evidence, cache=model.engine_cache,
            )
            if result.get("status") != "ok" or not result.get("answer"):
                raise HarnessError("EM²Mem could not answer. Check memory readiness and model configuration.")
            if preview:
                preview.flush()
            evidence = (result.get("raw", {}).get("selected_evidence") or result.get("retrieved_memories")
                        or result.get("short_term_results") or result.get("evidence_frames") or [])
        response = QueryResponse(
            answer=result["answer"], session_id=pipeline.sid, model_used=pipeline.model,
            evidence=evidence[:request.max_evidence] if request.include_evidence else [],
            latency_ms=(time.monotonic() - start) * 1000,
            metadata={"retrieval_mode": result.get("retrieval_mode"),
                      "sent_image_count": result.get("sent_image_count", 0),
                      "evidence_frames": (result.get("evidence_frames") or [])[:request.max_evidence]
                      if request.include_evidence else []})
    except Exception as exc:
        append_qa_history(pipeline.directory, session_id=pipeline.sid, question=request.question,
                          status="failed", error=type(exc).__name__)
        if isinstance(exc, HarnessError):
            raise
        raise HarnessError("EM²Mem query failed. Check runtime dependencies and model.") from None
    finally:
        query_model.reset(token)
    append_qa_history(pipeline.directory, session_id=pipeline.sid, question=request.question,
                      answer=response.answer, metadata={"model_used": pipeline.model,
                      "latency_ms": response.latency_ms, "retrieval_mode": response.metadata["retrieval_mode"]})
    return response
