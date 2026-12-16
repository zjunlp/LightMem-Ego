"""Evaluate missing evidence, current-tail requirements and partial answers."""
from __future__ import annotations

from typing import Any

from config_values import env_int as _env_int
from harnesses.em2mem_online.reasoning.query_constraints import resolve_query_constraints

from .cache_schema import has_valid_binding
from .question_intent import _is_summary_question_text, _is_visual_event_question

_PROVISIONAL_CAPTION_SOURCES = {"", "placeholder", "provisional", "fast", "rule", "mock", "none", "null"}


def _apply_current_tail_requirement(
    route_decision: dict[str, Any], sufficiency: dict[str, Any],
    cache_context: dict[str, Any] | None = None,
) -> None:
    """Carry a recent open-tail coverage requirement into fusion and packing."""
    if not sufficiency.get("requires_current_tail"):
        return
    constraints = route_decision.setdefault("query_constraints", {})
    cache_context = cache_context or {}
    if (cache_context.get("temporal_relation") == "same_time"
            and has_valid_binding(cache_context)
            and not constraints.get("requires_current")):
        # "That segment" requests a resolved past event, not the open tail
        # after whichever closed ST events happened to be retrieved.
        sufficiency["requires_current_tail"] = False
        sufficiency.setdefault("current_tail_coverage", {})["suppressed_reason"] = "resolved_historical_reference"
        return
    route_decision["requires_current_tail"] = True
    constraints["requires_current_tail"] = True
    tail_range = (sufficiency.get("current_tail_coverage") or {}).get("tail_range")
    if tail_range:
        constraints["current_tail_range"] = list(tail_range)
    memory_decision = route_decision.get("memory_router_decision")
    if isinstance(memory_decision, dict):
        memory_decision.setdefault("query_constraints", {}).update(constraints)
        memory_decision["requires_current_tail"] = True
    if cache_context is not None:
        cache_context["query_constraints"] = resolve_query_constraints("", query_constraints=constraints)


def _event_is_provisional(event: dict[str, Any]) -> bool:
    caption_source = str(event.get("caption_source") or "").strip().lower()
    status = str(event.get("status") or "").strip().lower()
    refined = str(event.get("event_caption_refined") or "").strip()
    return (
        caption_source in _PROVISIONAL_CAPTION_SOURCES
        or status in {"", "open", "provisional", "refine_failed"}
        or not refined
    )


def _diagnose_partial_memory(
    *,
    question: str,
    route_decision: dict[str, Any],
    current_results: list[dict[str, Any]] | None,
    short_term_results: list[dict[str, Any]] | None,
    memory_config: dict[str, Any] | None,
    visual_ready: bool,
    long_term_ready: bool,
) -> dict[str, Any]:
    current_results = current_results or []
    short_term_results = short_term_results or []
    config = memory_config if isinstance(memory_config, dict) else {}
    readiness = config.get("readiness") if isinstance(config.get("readiness"), dict) else {}
    lag = config.get("lag") if isinstance(config.get("lag"), dict) else {}

    provisional_events = [event for event in short_term_results if isinstance(event, dict) and _event_is_provisional(event)]
    has_short_term_frames = any((event.get("keyframes") or event.get("keyframe_paths")) for event in short_term_results if isinstance(event, dict))
    has_current_frames = any(
        ((item.get("current_selection") or {}).get("evidence_frames") or [])
        for item in current_results
        if isinstance(item, dict)
    )
    long_term_event_ready = bool(
        long_term_ready
        or config.get("long_term_partial_ready")
        or config.get("latest_ready_memory_version")
        or config.get("latest_fast_ready_version")
        or config.get("episodic_index_ready")
        or readiness.get("episodic_ready")
    )
    semantic_ready = bool(
        config.get("semantic_memory_ready")
        or config.get("latest_semantic_ready_version")
        or readiness.get("semantic_ready")
    )
    long_term_full_ready = bool(
        config.get("long_term_full_ready")
        or readiness.get("long_term_full_ready")
        or readiness.get("long_term_ready")
    )
    semantic_lagging = bool(lag.get("semantic_lagging") or config.get("semantic_lagging"))
    graph_lagging = bool(lag.get("graph_lagging") or config.get("graph_lagging"))

    reasons: list[str] = []
    if provisional_events:
        reasons.append("short_term_provisional")
        if any(not str(event.get("event_caption_refined") or "").strip() for event in provisional_events):
            reasons.append("refined_missing")
    if not long_term_event_ready:
        reasons.append("long_term_missing")
    elif not long_term_full_ready:
        reasons.append("long_term_partial")
    if not semantic_ready or semantic_lagging or graph_lagging:
        reasons.append("semantic_partial")
    if not visual_ready and (has_current_frames or has_short_term_frames):
        reasons.append("visual_index_missing")
    if current_results and not short_term_results and not long_term_ready:
        reasons.append("current_only")

    query_type = str(route_decision.get("query_type") or "")
    visual_event_question = _is_visual_event_question(question, query_type)
    summary_question = _is_summary_question_text(question, query_type)
    has_local_frames = bool(has_current_frames or has_short_term_frames)
    should_use_images = bool(has_local_frames and (visual_event_question or provisional_events or reasons))
    slow_memory_incomplete = bool("long_term_missing" in set(reasons))
    prefer_fast_local = bool(
        (current_results or short_term_results)
        and should_use_images
        and (visual_event_question or provisional_events or slow_memory_incomplete)
        and not long_term_event_ready
    )
    if not reasons and (current_results or short_term_results):
        completeness = "full"
    elif (current_results or short_term_results) and not long_term_ready:
        completeness = "provisional_only"
    else:
        completeness = "partial"
    return {
        "memory_completeness": completeness,
        "used_image_fallback": should_use_images,
        "image_fallback_reason": reasons[0] if reasons else ("current_only" if current_results else None),
        "image_fallback_reasons": list(dict.fromkeys(reasons)),
        "attached_image_count": 0,
        "provisional_event_count": len(provisional_events),
        "prefer_fast_local": prefer_fast_local,
        "visual_event_question": visual_event_question,
        "summary_question": summary_question,
        "slow_memory_incomplete": slow_memory_incomplete,
        "has_local_frames": has_local_frames,
        "long_term_event_ready": long_term_event_ready,
    }


def _apply_image_fallback_to_route(route_decision: dict[str, Any], diagnostics: dict[str, Any]) -> None:
    if not diagnostics.get("used_image_fallback"):
        return
    if route_decision.get("use_image_evidence_source") == "user_override" and not route_decision.get("use_image_evidence"):
        return
    requested_max_images = max(0, int(route_decision.get("max_image_evidence") or 0))
    if "max_image_evidence" in route_decision and requested_max_images == 0:
        return
    if requested_max_images == 0 and route_decision.get("use_image_evidence_source") == "user_override":
        return
    route_decision["use_image_evidence"] = True
    route_decision["use_image_evidence_source"] = "auto_partial_memory_fallback" if route_decision.get("use_image_evidence_source") != "user_override" else "user_override"
    fallback_max_images = max(0, _env_int("EM2MEM_PARTIAL_MEMORY_IMAGE_FALLBACK_MAX_IMAGES", 3))
    per_evidence_limit = max(0, _env_int("EM2MEM_IMAGES_PER_EVIDENCE_LIMIT", 3))
    fallback_cap = min(fallback_max_images, per_evidence_limit) if per_evidence_limit > 0 else 0
    # Missing visual embeddings affects retrieval, not available image capacity.
    route_decision["max_image_evidence"] = requested_max_images if requested_max_images > 0 else fallback_cap
    route_decision["evidence_frames_k"] = max(
        int(route_decision.get("evidence_frames_k") or 0),
        _env_int("EM2MEM_PARTIAL_MEMORY_IMAGE_FALLBACK_FRAME_K", 6),
    )
    warnings = route_decision.setdefault("warnings", [])
    message = "partial/provisional memory detected; attaching local visual frames as primary evidence"
    if message not in warnings:
        warnings.append(message)


def _attach_memory_completeness(result: dict[str, Any], diagnostics: dict[str, Any], attached_image_count: int | None = None) -> None:
    if not diagnostics:
        return
    count = int(attached_image_count if attached_image_count is not None else diagnostics.get("attached_image_count") or 0)
    result["memory_completeness"] = diagnostics.get("memory_completeness") or "full"
    result["used_image_fallback"] = bool(diagnostics.get("used_image_fallback") and count > 0)
    result["image_fallback_reason"] = diagnostics.get("image_fallback_reason")
    result["image_fallback_reasons"] = diagnostics.get("image_fallback_reasons", [])
    result["attached_image_count"] = count
    result["provisional_event_count"] = int(diagnostics.get("provisional_event_count") or 0)
    result.setdefault("raw", {})["partial_memory_diagnostics"] = {**diagnostics, "attached_image_count": count}


def _mark_partial_fallback(
    result: dict[str, Any],
    *,
    reason: str,
    sources: list[str],
    warning: str,
    visible: bool = True,
) -> dict[str, Any]:
    result["status"] = "ok" if result.get("status") in {None, "not_ready"} else result.get("status")
    result["memory_completeness"] = "partial"
    result["fallback_reason"] = reason
    result["used_memory_sources"] = list(dict.fromkeys(sources))
    result["answer_completeness"] = {"level": "partial", "reason": reason, "visible_to_user": visible}
    warnings = result.setdefault("warnings", [])
    if warning and warning not in warnings:
        warnings.append(warning)
    stream_warnings = result.setdefault("stream_warnings", [])
    if warning and warning not in stream_warnings:
        stream_warnings.append(warning)
    result.setdefault("raw", {})["fallback_reason"] = reason
    return result
