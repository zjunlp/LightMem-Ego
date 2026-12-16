"""Query latency, evidence provenance and evaluation traces."""
import time
from typing import Any


def _ms(start: float, end: float | None = None) -> int:
    end = time.perf_counter() if end is None else end
    return int(round((end - start) * 1000))


def _qa_generation_ms(qa_result: Any) -> int | None:
    debug = getattr(qa_result, "llm_debug", None)
    if not isinstance(debug, dict):
        return None
    candidates = [
        debug.get("answer_generation_ms"),
        debug.get("text_only_fallback_generation_ms"),
        debug.get("primary_answer_generation_ms"),
    ]
    fallback_debug = debug.get("text_only_fallback_debug")
    if isinstance(fallback_debug, dict):
        candidates.insert(0, fallback_debug.get("answer_generation_ms"))
    for value in candidates:
        try:
            if value is not None:
                return max(0, int(round(float(value))))
        except Exception:
            continue
    return None


def _qa_timing_ms(qa_result: Any) -> dict[str, Any]:
    timing = getattr(qa_result, "timing_ms", None)
    return dict(timing) if isinstance(timing, dict) else {}


def _eval_utc_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(timezone.utc).isoformat()


def _eval_duration_ms(start: float) -> int:
    return int(round(max(0.0, time.perf_counter() - start) * 1000))


def _new_eval_trace() -> dict[str, Any]:
    return {
        "trace_schema_version": 1,
        "query_started_at": _eval_utc_now_iso(),
        "retrieval_started_at": None,
        "retrieval_finished_at": None,
        "prompt_ready_at": None,
        "generation_started_at": None,
        "generation_finished_at": None,
        "query_finished_at": None,
        "stage_durations_ms": {},
        "llm_api": None,
    }


def _eval_mark(trace: dict[str, Any] | None, key: str) -> None:
    if isinstance(trace, dict) and not trace.get(key):
        trace[key] = _eval_utc_now_iso()


def _first_api_timing(value: Any) -> dict[str, Any] | None:
    if not isinstance(value, dict):
        return None
    timing = value.get("api_timing")
    if isinstance(timing, dict):
        return timing
    if value.get("llm_call_started_at") or value.get("llm_call_finished_at"):
        return {
            "api_request_started_at": value.get("llm_call_started_at"),
            "api_response_finished_at": value.get("llm_call_finished_at"),
            "api_duration_ms": value.get("llm_call_duration_ms"),
            "request_path": "model.generate",
        }
    for key in ("primary_generation", "text_only_fallback", "last_debug"):
        nested = value.get(key)
        found = _first_api_timing(nested)
        if found:
            return found
    return None


def _populate_eval_trace_from_result(trace: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
    raw = result.get("raw") if isinstance(result.get("raw"), dict) else {}
    llm_debug = raw.get("llm_debug") if isinstance(raw, dict) else None
    timing = _first_api_timing(llm_debug)
    if timing:
        trace["llm_api"] = timing
        trace.setdefault("llm_api_history", [])
        if timing not in trace["llm_api_history"]:
            trace["llm_api_history"].append(timing)
        trace["prompt_ready_at"] = trace.get("prompt_ready_at") or timing.get("api_request_started_at")
        trace["generation_started_at"] = trace.get("generation_started_at") or timing.get("api_request_started_at")
        trace["generation_finished_at"] = trace.get("generation_finished_at") or timing.get("api_response_finished_at")
    trace["retrieval_started_at"] = trace.get("retrieval_started_at") or trace.get("query_started_at")
    trace["retrieval_finished_at"] = trace.get("retrieval_finished_at") or trace.get("generation_started_at")
    trace["query_finished_at"] = trace.get("query_finished_at") or _eval_utc_now_iso()
    return trace


def _eval_score_and_source(item: dict[str, Any]) -> tuple[Any, str]:
    for key in ("final_score", "retrieval_score", "score", "visual_score", "semantic_score"):
        value = item.get(key)
        if value is not None:
            return value, key
    source = str(item.get("source_memory") or item.get("source_type") or "").lower()
    if "cur" in source or "current" in source:
        return None, "not_available_for_current_observation"
    return None, "not_available"


def _eval_evidence_type(item: dict[str, Any]) -> str:
    text = " ".join(
        str(item.get(key) or "").lower()
        for key in ("source_memory", "source_type", "source", "evidence_id")
    )
    if "semantic" in text or "m_sem" in text or "msem" in text:
        return "long_term_semantic"
    if "episodic" in text or "m_lt" in text or "mlt" in text or "long" in text:
        return "long_term_episodic"
    if "m_st" in text or "mst" in text or "short" in text or item.get("event_id"):
        return "short_term_event"
    if "m_cur" in text or "mcur" in text or "current" in text:
        return "current_observation"
    if item.get("transcript"):
        return "transcript_snippet"
    if item.get("image_path") or item.get("keyframe_paths") or item.get("path"):
        return "visual_frame"
    return "unknown"


def _annotate_eval_evidence(items: Any) -> Any:
    if not isinstance(items, list):
        return items
    for index, item in enumerate(items, start=1):
        if not isinstance(item, dict):
            continue
        item.setdefault("eval_rank", index)
        score, source = _eval_score_and_source(item)
        item.setdefault("eval_score", score)
        item.setdefault("eval_score_source", source)
        item.setdefault("eval_evidence_type", _eval_evidence_type(item))
    return items


def _finalize_eval_trace(result: dict[str, Any], trace: dict[str, Any]) -> dict[str, Any]:
    trace = _populate_eval_trace_from_result(trace, result)
    _annotate_eval_evidence(result.get("selected_evidence"))
    durations = trace.setdefault("stage_durations_ms", {})
    latency = result.get("latency") if isinstance(result.get("latency"), dict) else {}
    if latency:
        durations.setdefault("retrieval_ms", sum(
            int(latency.get(key) or 0)
            for key in (
                "text_retrieval_ms",
                "visual_retrieval_ms",
                "short_term_retrieval_ms",
                "fusion_ms",
                "memory_fusion_ms",
                "evidence_pack_ms",
            )
        ))
        durations.setdefault("answer_generation_ms", latency.get("generation_ms") or latency.get("em2mem_answer_ms"))
        durations.setdefault("end_to_end_qa_ms", latency.get("total_ms"))
    result["eval_trace"] = trace
    return result
