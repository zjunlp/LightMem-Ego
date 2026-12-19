"""Build evidence prompts and local evidence summaries."""
from __future__ import annotations

import json
import os
from typing import Any

from config_values import env_int as _env_int
from harnesses.em2mem_online.memory.current.mcur_query import STATE_GROUNDING_INSTRUCTION
from harnesses.em2mem_online.reasoning.query_constraints import prompt_query_constraints
from harnesses.em2mem_online.retrieval.evidence_content import prompt_evidence, token_estimate

from .evidence_packer import image_evidence_label
from .evidence_validation import validate_evidence
from .query_time import _safe_float
from .question_intent import _is_summary_question_text


def _answer_language_instruction() -> str:
    language = str(os.getenv("EM2MEM_ANSWER_LANGUAGE", "zh") or "zh").strip().lower()
    if language in {"zh", "cn", "chinese", "中文", "zh-cn", "zh_hans", "zh-hans", "simplified_chinese"}:
        return "请始终用简体中文回答，不要使用繁体中文。即使证据文本是英文，也要翻译和概括成简体中文；专有名词、文件名、模型名可以保留原文。"
    if language in {"en", "english"}:
        return "Answer in English."
    if language in {"auto", "same", "same_as_question"}:
        return "Answer in the same language as the question."
    return f"Answer in {language}."


def _is_cjk(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text or "")


def _build_short_term_answer(question: str, short_term_results: list[dict[str, Any]]) -> str:
    del question
    if not short_term_results:
        return "No recent short-term events are available yet."
    lines = []
    refined_count = 0
    for item in short_term_results[:3]:
        start = _safe_float(item.get("start_time"))
        end = _safe_float(item.get("end_time"), start)
        caption = (
            item.get("event_caption_refined")
            or item.get("event_caption_fast")
            or item.get("event_caption_placeholder")
            or "A provisional short-term event is available."
        )
        if item.get("event_caption_refined"):
            refined_count += 1
        transcript = item.get("transcript") or ""
        suffix = ""
        if transcript and transcript not in caption:
            suffix = f" transcript: {transcript}"
        lines.append(f"{start:.1f}-{end:.1f}s: {caption}{suffix}")
    all_refined = refined_count == min(3, len(short_term_results))
    note = "These short-term micro-events include refined captions." if all_refined else "Some short-term micro-events are still provisional."
    return "From short-term memory: " + "; ".join(lines) + f". {note}"


def _build_local_evidence_answer(
    *,
    question: str,
    text_results: list[dict[str, Any]],
    visual_results: list[dict[str, Any]],
    fused_results: list[dict[str, Any]],
    short_term_results: list[dict[str, Any]],
) -> str:
    if short_term_results and not (text_results or visual_results or fused_results):
        return _build_short_term_answer(question, short_term_results)
    snippets: list[str] = []
    for item in text_results[:3]:
        caption = str(item.get("caption") or "").strip()
        if caption:
            snippets.append(f"{item.get('start_time', '')}-{item.get('end_time', '')}: {caption}")
    source_visuals: list[dict[str, Any]] = []
    for fused in fused_results[:3]:
        source_visuals.extend(fused.get("visual_items", []) or [])
    source_visuals.extend(visual_results[:3])
    for item in source_visuals[:3]:
        caption = str(item.get("keyframe_caption") or item.get("segment_caption") or "").strip()
        if caption:
            snippets.append(f"{item.get('timestamp', '')}s: {caption}")
    for item in short_term_results[:3]:
        caption = (
            item.get("event_caption_refined")
            or item.get("event_caption_fast")
            or item.get("event_caption_placeholder")
            or item.get("transcript")
            or ""
        )
        if caption:
            snippets.append(f"{item.get('start_time')}-{item.get('end_time')}s: {caption}")
    if not snippets:
        return "Evidence was retrieved, but LLM answer generation failed after retries."
    return "LLM answer generation failed after retries. Local evidence summary: " + "; ".join(snippets[:5])


def _build_short_term_llm_prompt(
    question: str, short_term_results: list[dict[str, Any]], pack_summary: dict[str, Any],
    selected_evidence: list[dict[str, Any]] | None = None,
    *, evidence_budget: dict[str, Any] | None = None,
) -> str:
    from harnesses.em2mem_online.retrieval.evidence_coverage import GROUNDING_INSTRUCTION
    pack_summary = pack_summary or {}
    evidence = []
    prompt_limit = _env_int("EM2MEM_MST_SUMMARY_PROMPT_EVENTS", 16) if _is_summary_question_text(question) else 8
    for item in short_term_results[: max(1, prompt_limit)]:
        evidence.append({
            "event_id": item.get("event_id"),
            "score": item.get("score"),
            "start_time": item.get("start_time"),
            "end_time": item.get("end_time"),
            "status": item.get("status"),
            "caption_source": item.get("caption_source"),
            "caption": (
                item.get("event_caption_refined")
                or item.get("event_caption_fast")
                or item.get("event_caption_placeholder")
                or ""
            ),
            "transcript": item.get("transcript"),
            "boundary_reason": item.get("boundary_reason"),
            "diff_score": item.get("diff_score"),
            "main_actions": item.get("main_actions", []),
            "state_changes": item.get("state_changes", []),
            "visual_observations": item.get("visual_observations", []),
            "observed_frames": (item.get("refine") or {}).get("observed_frames", []),
            "keyframes": [
                {
                    "timestamp": frame.get("timestamp"),
                    "path": frame.get("path"),
                    "role": frame.get("role"),
                }
                for frame in (item.get("keyframes") or [])[:2]
                if isinstance(frame, dict)
            ],
        })
    if selected_evidence is not None:
        # The same authoritative event set supplies text and images, including
        # the unrefined current tail when the closed ST events stop earlier.
        evidence, budget_stats = prompt_evidence(
            question, selected_evidence,
            max_tokens=max(256, _env_int("EM2MEM_PROMPT_EVIDENCE_TOKENS", 6000)),
            image_paths=pack_summary.get("sent_image_paths", []),
            constraints=pack_summary.get("query_constraints"),
        )
        if evidence_budget is not None:
            evidence_budget.update(budget_stats)
    return (
        "You are answering a question about recent first-person video short-term memory.\n"
        "Use only the selected memory evidence below. Current rolling frames and open events are unrefined; "
        "do not assume they have been visually described. Some events may be provisional; say uncertainty when needed.\n"
        "If keyframes/images are attached, use the visible content as primary evidence and do not treat placeholder captions as final facts.\n"
        f"{_answer_language_instruction()} Be concise.\n\n"
        f"Question: {question}\n\n"
        "Explicit requested times take precedence over cache context. Do not turn a missing observation into a negative fact.\n"
        f"{STATE_GROUNDING_INSTRUCTION}\n"
        f"{GROUNDING_INSTRUCTION}\n"
        f"Query constraints:\n{json.dumps(prompt_query_constraints(pack_summary.get('query_constraints')), ensure_ascii=False, default=str)}\n\n"
        f"Selected memory evidence:\n{json.dumps(evidence, ensure_ascii=False, indent=2, default=str)}"
    )


def build_visual_answer_prompt(
    question: str,
    retrieval_mode: str,
    text_results: list[dict[str, Any]],
    visual_results: list[dict[str, Any]],
    fused_results: list[dict[str, Any]],
    short_term_results: list[dict[str, Any]] | None = None,
    selected_evidence: list[dict[str, Any]] | None = None,
    query_constraints: dict[str, Any] | None = None,
    image_paths: list[str] | None = None,
    evidence_budget: dict[str, Any] | None = None,
    image_labels: list[dict[str, Any]] | None = None,
    token_budget: int | None = None,
    frame_lookup: bool = False,
) -> str:
    short_term_results = short_term_results or []
    authoritative_evidence = selected_evidence is not None
    selected_evidence = selected_evidence or []
    final_evidence: list[dict[str, Any]] = []
    final_prompt_limit = max(1, len(selected_evidence) or len(text_results) or len(short_term_results))
    if frame_lookup and image_labels and len(image_labels) >= 2:
        # Captions retrieve the images. Only pixels and their timestamps
        # establish the observed order, never list position or event start.
        if evidence_budget is not None:
            evidence_budget.update(estimated_tokens=token_estimate(image_labels),
                                   direct_capture_ids=[row["evidence_id"] for row in image_labels])
        return (
            f"{_answer_language_instruction()}\nQuestion: {question}\n"
            "Inspect each attached image and use its capture time, not list order. The images are "
            "candidates, not proof. Compare the earliest visible examples of the two requested scenes. "
            "Give just one concise sentence per scene in time order with a visible detail and capture time. "
            "Do not include internal IDs. Check on-screen text and preserve spelling. "
            "Do not infer exact onset, duration, identity or transitions. If either scene or the order "
            "is uncertain, identify the missing evidence explicitly."
        )
    if selected_evidence:
        final_evidence, budget_stats = prompt_evidence(question, selected_evidence, max_tokens=token_budget or max(256, _env_int("EM2MEM_PROMPT_EVIDENCE_TOKENS", 6000)), image_paths=image_paths, constraints=query_constraints, image_labels=image_labels)
        if evidence_budget is not None:
            evidence_budget.update(budget_stats)

    # The fusion result is the authoritative, deduplicated evidence set. Only
    # fall back to raw retrieval payloads if fusion returned nothing.
    if not final_evidence and not authoritative_evidence:
        for item in text_results[: max(1, final_prompt_limit)]:
            final_evidence.append({
                "source": "M_lt",
                "time": [item.get("start_time"), item.get("end_time")],
                "caption": item.get("caption") or "",
                "transcript": item.get("transcript") or "",
                "status": "final",
            })
    if not final_evidence and not authoritative_evidence:
        seen_visual: set[tuple[Any, Any, str]] = set()
        visual_items = [
            visual
            for fused in fused_results
            for visual in (fused.get("visual_items", []) or [])
        ] + list(visual_results)
        for item in visual_items:
            caption = item.get("keyframe_caption") or item.get("segment_caption") or ""
            key = (item.get("start_time"), item.get("end_time"), str(caption))
            if not caption or key in seen_visual:
                continue
            seen_visual.add(key)
            final_evidence.append({
                "source": "M_lt_visual",
                "time": [item.get("start_time") if item.get("start_time") is not None else item.get("timestamp"),
                         item.get("end_time") if item.get("end_time") is not None else item.get("timestamp")],
                "caption": caption,
                "transcript": "",
                "status": "final",
            })
            if len(final_evidence) >= max(1, final_prompt_limit):
                break
    if not final_evidence and not authoritative_evidence:
        for item in short_term_results[: max(1, final_prompt_limit)]:
            final_evidence.append({
                "source": "M_st",
                "time": [item.get("start_time"), item.get("end_time")],
                "caption": (
                    item.get("event_caption_refined")
                    or item.get("event_caption_fast")
                    or item.get("event_caption_placeholder")
                    or ""
                ),
                "transcript": item.get("transcript") or "",
                "status": item.get("status") or "provisional",
            })
    if image_labels is None:
        image_labels = [image_evidence_label(path, selected_evidence) for path in image_paths or []]
    phase_grounding = (
        "For an initial-versus-later comparison, judge what was observable in each phase separately. "
        "If a required detail in the initial view is cropped, occluded or missing, keep that detail uncertain. "
        "A clear later view can suggest continuity, but cannot by itself establish what was identifiable initially.\n"
        if (query_constraints or {}).get("temporal_preference") == "earlier_and_later" else ""
    )
    if (image_labels and final_evidence and all(row.get("capture_seconds") or row.get("missing_visual_intervals")
            for row in final_evidence) and all(row.get("source") == "M_lt" for row in final_evidence)):
        return (
            f"{_answer_language_instruction()}\nQuestion: {question}\n{phase_grounding}"
            "Use only the labeled images. Check each requested time separately, including background details. "
            "Answer directly and concisely, one clause per part, with relevant capture times. "
            "For motion, compare the first and last captures within each requested window. Describe the "
            "visible outcome when shown. A single still cannot establish a transition. "
            "Do not guess equipment or causes. Never infer across windows. "
            "Preserve spelling of names exactly. State which evidence is missing or unclear and leave those details unknown.\n"
            f"Query constraints: {json.dumps(prompt_query_constraints(query_constraints), ensure_ascii=False)}\n"
            f"Evidence: {json.dumps(final_evidence, ensure_ascii=False, separators=(',', ':'), default=str)}"
        )
    return (
        "You are answering a question about a first-person video session.\n"
        "Use only the evidence and attached frames below. Do not invent facts; if evidence is provisional or insufficient, say so briefly. "
        f"{_answer_language_instruction()}\n\n"
        f"Question: {question}\n"
        f"{phase_grounding}"
        "Before answering, check every requested time window and every directly visible occurrence among the supplied images. Report distinct action periods separated by an observed different state; do not answer only the first matching image. For before/after questions, look for repeated occurrences on both sides and avoid implying an action happened only once. If a requested side has no direct image, say exactly which side is missing. Prefer clear direct images over weaker neighboring samples; a weak sample does not negate a clearer image already supplied. Use generic visible vehicle/object categories unless the subtype is directly distinguishable; a short visible vehicle line does not by itself establish a traffic jam, and phone-to-ear does not establish a connected call.\n"
        f"Query constraints: {json.dumps(prompt_query_constraints(query_constraints), ensure_ascii=False)}\n"
        f"Evidence checks: {json.dumps(validate_evidence(question, final_evidence, image_labels, query_constraints, source_events=selected_evidence), ensure_ascii=False)}\n"
        "Explicit question times override cached context. Describe only the requested actor and interval. "
        "Cached citation times are observation anchors, not exhaustive boundaries of an action. "
        "Additional retrieved events and weakly annotated images are inspection candidates, not proof of a requested condition. "
        "Use the event narratives as evidence for their recorded times even when no image of that phase is attached. "
        "Later clear images cannot replace an earlier recorded occurrence. Evidence checks are mechanical diagnostics, not proof that the question is fully covered. "
        "Check the original question's described phase and subject; do not combine different occurrences to satisfy it. "
        "For first/earliest, distinguish earliest observed evidence from a proven first occurrence. "
        "For simultaneous conditions, require the same person and instant; separate facts are insufficient. "
        f"{STATE_GROUNDING_INSTRUCTION}\n"
        f"Evidence: {json.dumps(final_evidence, ensure_ascii=False, separators=(',', ':'), default=str)}\n\n"
        "Image labels give exact capture times; event ranges are not exact action start/end times. "
        "Parent summaries are broader background, not proof that an action happened in every child event. "
        "Semantic support_count counts supporting records, not occurrences. Distinguish first observed appearance from later continuation. "
        "For action-time questions retain earlier matching observations even when later images are clearer; report distinct supported episodes without inventing a transition between sampled frames. "
        "Match each requested time to its own labeled frame or timed observation. "
        "Do not transfer objects or actions from other moments in a long event. "
        "A missing interval must remain unknown even when nearby footage suggests an answer. "
        "Answer the exact question directly. For a simple factual question use one short sentence, "
        "without retelling the scene or listing internal IDs. Keep any uncertainty explicit. "
        "For summaries, multiple parts, comparisons, repeated events or requests for explanation or evidence, "
        "give all requested details and relevant times."
    )
