"""Annotate answers with ingestion lag, source coverage and recent evidence."""
from __future__ import annotations

from pathlib import Path
from typing import Any

from harnesses.em2mem_online.memory.short_term.mst_store import MSTStore
from harnesses.em2mem_online.streaming.pipeline.stream_timeline import append_timeline_event

from .stream_query_context import load_stream_query_context


def _stream_answer_completeness(stream_context: dict[str, Any]) -> dict[str, Any]:
    if not stream_context.get("is_stream_session"):
        return {"level": "complete", "reason": "none", "visible_to_user": False}
    if stream_context.get("recommended_answer_policy") == "limited":
        return {"level": "limited", "reason": "current_only", "visible_to_user": False}
    reasons = []
    if stream_context.get("asr_lagging"):
        reasons.append("asr_lagging")
    if stream_context.get("semantic_lagging"):
        reasons.append("semantic_lagging")
    if stream_context.get("memory_lagging"):
        reasons.append("memory_lagging")
    if reasons:
        return {"level": "partial", "reason": "|".join(reasons), "visible_to_user": False}
    return {"level": "complete", "reason": "none", "visible_to_user": False}


def _stream_warnings(stream_context: dict[str, Any]) -> list[str]:
    if not stream_context.get("is_stream_session"):
        return []
    warnings = []
    if stream_context.get("asr_lagging"):
        warnings.append("ASR is still processing recent chunks")
    if stream_context.get("semantic_lagging"):
        warnings.append("Semantic memory is lagging behind fast episodic memory")
    if stream_context.get("graph_lagging"):
        warnings.append("Graph memory is lagging behind fast episodic memory")
    if stream_context.get("memory_lagging"):
        warnings.append("Long-term memory is still catching up with recent stream events")
    if stream_context.get("latest_processed_chunk_index", -1) < stream_context.get("latest_uploaded_chunk_index", -1):
        warnings.append("Stream processing is behind latest uploaded chunk")
    return warnings


def _used_memory_sources(result: dict[str, Any]) -> list[str]:
    sources: list[str] = []
    fusion = result.get("fusion_summary") if isinstance(result.get("fusion_summary"), dict) else {}
    for item in fusion.get("selected_memory_sources", []) or []:
        if item and item not in sources:
            sources.append(str(item))
    for key, source in (("current_results", "M_cur"), ("short_term_results", "M_st"), ("text_results", "M_lt"), ("retrieved_memories", "M_lt")):
        values = result.get(key)
        if values and source not in sources:
            sources.append(source)
    return sources


def _is_summary_or_semantic_question(question: str, result: dict[str, Any]) -> bool:
    query_type = str(result.get("query_type") or "")
    if query_type in {"long_term_summary", "temporal_reasoning", "entity_tracking"}:
        return True
    text = str(question or "").lower()
    keywords = ("总结", "概括", "到目前为止", "主要发生", "整个视频", "关系", "状态变化", "summary", "summarize", "overall", "relationship")
    return any(keyword in text for keyword in keywords)


def _append_recent_stream_supplement(
    result: dict[str, Any],
    *,
    session_dir: Path,
    question: str,
    limit: int = 2,
) -> bool:
    if limit <= 0 or (result.get("memory_route") or {}).get("use_short_term") is False:
        return False
    if not _is_summary_or_semantic_question(question, result):
        return False
    try:
        events = MSTStore(session_dir).load_events()
    except Exception:
        return False
    if not events:
        return False
    existing_ranges: list[tuple[float, float]] = []
    for key in ("selected_evidence", "retrieved_memories", "text_results"):
        for item in result.get(key, []) or []:
            if not isinstance(item, dict):
                continue
            try:
                existing_ranges.append((float(item.get("start_time", 0.0) or 0.0), float(item.get("end_time", item.get("start_time", 0.0)) or 0.0)))
            except Exception:
                continue
    supplements = []
    for event in sorted(events, key=lambda item: float(item.get("end_time", item.get("start_time", 0.0)) or 0.0), reverse=True):
        try:
            start = float(event.get("start_time", 0.0) or 0.0)
            end = float(event.get("end_time", start) or start)
        except Exception:
            continue
        if any(max(start, a) <= min(end, b) and min(end, b) - max(start, a) >= 0.5 * max(0.1, end - start) for a, b in existing_ranges):
            continue
        caption = (
            event.get("event_caption_refined")
            or event.get("event_caption_fast")
            or event.get("retrieval_text")
            or event.get("transcript")
            or ""
        )
        if not caption:
            continue
        frames = event.get("keyframes", []) or []
        supplements.append(
            {
                "evidence_id": event.get("event_id"),
                "source_memory": "M_st",
                "source": "recent_stream_supplement",
                "source_type": "micro_event",
                "start_time": start,
                "end_time": end,
                "timestamp": (start + end) / 2.0,
                "caption": caption,
                "transcript": event.get("transcript", ""),
                "keyframe_paths": [frame.get("path") for frame in frames if isinstance(frame, dict) and frame.get("path")],
                "status": event.get("status"),
                "metadata": event,
            }
        )
        if len(supplements) >= limit:
            break
    if not supplements:
        return False
    # This code runs after generation. Keep optional display context separate
    # from evidence actually selected and sent to the answering model.
    result["stream_supplement"] = supplements
    result["stream_supplement_used_for_generation"] = False
    return True


def _attach_stream_query_awareness(result: dict[str, Any], *, session_id: str, session_dir: Path, sessions_root: Path, project_root: Path, question: str) -> dict[str, Any]:
    stream_context = load_stream_query_context(session_id, sessions_root=sessions_root, project_root=project_root, question=question)
    if not stream_context.get("is_stream_session"):
        return result
    used_supplement = _append_recent_stream_supplement(result, session_dir=session_dir, question=question)
    result["stream_context"] = stream_context
    existing_completeness = result.get("answer_completeness") if isinstance(result.get("answer_completeness"), dict) else {}
    if existing_completeness.get("visible_to_user") or existing_completeness.get("level") in {"partial", "limited"}:
        result["answer_completeness"] = existing_completeness
    else:
        result["answer_completeness"] = _stream_answer_completeness(stream_context)
    existing_sources = list(result.get("used_memory_sources") or [])
    result["used_memory_sources"] = list(dict.fromkeys(existing_sources + _used_memory_sources(result)))
    result["stream_supplement_available"] = bool(used_supplement)
    result["used_stream_supplement"] = False
    result["stream_warnings"] = list(dict.fromkeys((result.get("stream_warnings") or []) + _stream_warnings(stream_context)))
    result.setdefault("raw", {})
    if isinstance(result["raw"], dict):
        result["raw"]["stream_context"] = stream_context
        result["raw"]["answer_completeness"] = result["answer_completeness"]
    append_timeline_event(
        session_dir,
        "query_answered",
        metadata={
            "question": question,
            "query_type": result.get("query_type"),
            "used_memory_sources": result.get("used_memory_sources", []),
            "stream_policy": stream_context.get("recommended_answer_policy"),
            "asr_lagging": stream_context.get("asr_lagging"),
            "semantic_lagging": stream_context.get("semantic_lagging"),
            "latency_ms": (result.get("latency") or {}).get("total_ms") if isinstance(result.get("latency"), dict) else None,
            "answer_completeness": result["answer_completeness"].get("level"),
        },
    )
    return result
