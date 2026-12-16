"""Attach evidence and provenance after long-term ranking, before multimodal fusion."""
from collections import defaultdict
from typing import Any

from harnesses.em2mem_online.memory.time import event_time_seconds
from harnesses.em2mem_online.retrieval.evidence_content import (
    comparison_observation_matches,
    has_multiple_object_targets,
    supplemental_observation_matches,
    supplemental_requirement_support,
    visual_time_windows,
)
from .query_time import _hhmmssff_to_seconds


def _merge_supplemental_events(*, question: str, selected_events: list[dict[str, Any]],
                               selected_doc_ids: list[str], event_scores: dict[str, Any],
                               catalog: list[dict[str, Any]], hits: list[tuple[str, float]],
                               constraints: dict[str, Any], summarize: Any) -> list[dict[str, Any]]:
    """Keep rule matches separate from original retrieval scores.

    Existing selector hits gain the same requirement metadata as newly added
    evidence. Unscored additions remain explicit, for a bounded supplemental
    slot downstream rather than numeric competition with dense scores.
    """
    catalog_by_id = {str(row.get("doc_id") or row.get("evidence_doc_id")): row for row in catalog}
    selected_by_id = {str(row.get("doc_id")): row for row in selected_events}
    def mark(event, match_score, support):
        event.update(supplement_match_score=match_score, requirement_support=support)
        # The checked source observation must reach text/image packing too,
        # not merely protect a candidate through an opaque metadata flag.
        observations = list(event.get("visual_observations") or [])
        observation = support.get("observation")
        if observation and observation not in observations:
            event["visual_observations"] = observations + [observation]
    pending = []
    for doc_id, match_score in hits:
        source = catalog_by_id.get(doc_id)
        if source is None:
            continue
        support = supplemental_requirement_support(question, source, constraints)
        if not support.get("observation_matched"):
            continue
        if doc_id in selected_by_id:
            mark(selected_by_id[doc_id], match_score, support)
        else:
            pending.append((doc_id, match_score, support))
    comparison = bool((constraints.get("requirements") or {}).get("comparison"))
    if comparison and len(pending) > 2:
        pending = [pending[0], pending[-1]]
    added = []
    for doc_id, match_score, support in pending[:2 if comparison else 1]:
        extra = summarize(doc_id)
        if not extra:
            continue
        event = extra[0]
        original = event_scores.get(doc_id) or {}
        if original.get("score") is not None:
            event.update(original)
            event.setdefault("score_policy", "absolute_projected_score_s_over_1_plus_s")
            event.setdefault("score_provenance", "episodic_projection")
        else:
            event.update(score=None, raw_score=None, score_policy="unscored_supplemental_observation",
                         score_provenance="not_retrieved")
        event["supplemental"] = True
        mark(event, match_score, support)
        selected_events.append(event)
        selected_by_id[doc_id] = event
        if doc_id not in selected_doc_ids:
            selected_doc_ids.append(doc_id)
        added.append({"doc_id": doc_id, "supplement_match_score": match_score,
                      "score": event.get("score"), "score_provenance": event.get("score_provenance"),
                      "requirement_support": support})
    return added


def collect_long_term_evidence(memory, query_rag, qa_result, question, route_decision, evidence_by_doc_id, effective_until_time):
    selected_events = query_rag.summarize_selected_events(memory, qa_result.selected_doc_ids)
    constraints = route_decision.get("query_constraints") or {}
    supplemental = []
    multiple_targets = has_multiple_object_targets(question)
    needs_supplement = multiple_targets or any((constraints.get("requirements") or {}).get(key) for key in ("earliest", "simultaneous", "comparison"))
    if needs_supplement:
        catalog = list({str(row.get("doc_id") or row.get("evidence_doc_id")): row for row in evidence_by_doc_id.values()}.values())
        cutoff = _hhmmssff_to_seconds(effective_until_time)
        catalog = [row for row in catalog if (end := event_time_seconds(row.get("end_time"))) is not None and end <= cutoff]
        matcher = (comparison_observation_matches if (constraints.get("requirements") or {}).get("comparison")
                   else supplemental_observation_matches)
        # Match the long-term records as published. Fine short-term
        # observations enter through M_st retrieval, not archive hydration
        # of an M_lt candidate (including multi-condition questions).
        hits = matcher(question, catalog, constraints)
        supplemental = _merge_supplemental_events(
            question=question, selected_events=selected_events,
            selected_doc_ids=qa_result.selected_doc_ids,
            event_scores=getattr(qa_result, "event_scores", {}) or {},
            catalog=catalog, hits=hits, constraints=constraints,
            summarize=lambda doc_id: query_rag.summarize_selected_events(memory, [doc_id]),
        )
    route_decision["supplemental_retrieval"] = {"passes": int(needs_supplement), "added_events": supplemental}
    supporting_semantic_facts = query_rag.summarize_semantic_facts(memory, qa_result.semantic_fact_ids)
    by_event = defaultdict(list)
    for fact in supporting_semantic_facts:
        for event_id in dict.fromkeys(fact.get("support_event_ids") or ()):
            by_event[event_id].append(fact)
    for event in selected_events:
        event.update((getattr(qa_result, "event_scores", {}) or {}).get(str(event.get("doc_id")), {}))
        event["supporting_facts"] = list(by_event.get(event.get("doc_id"), ()))
        episodic = memory.episodic_memory
        parent = episodic.get_parent_caption(str(event.get("doc_id")), "3min") if hasattr(episodic, "get_parent_caption") else None
        if parent is not None:
            event["parent_context"] = [{"doc_id": parent.doc_id, "scope": "coarse background; not localized to this child event", "start_time": parent.start_time, "end_time": parent.end_time, "caption": parent.text, "visual_summary": parent.visual_summary}]
    return selected_events, supporting_semantic_facts


def time_anchors(memory, question, constraints, until_time, catalog):
    """Bypass semantic ranking if every requested visual instant has a unique owner."""
    from config_values import env_bool
    from em2mem.memory.utils import QAResult

    windows = visual_time_windows(question, constraints)
    if (not windows or not env_bool("EM2MEM_DIRECT_TIME_LOOKUP", True)
            or getattr(getattr(memory, "embedding_model", None), "text_backend", None) != "openai"):
        return None
    episodic = memory.episodic_memory
    owners = []
    for lo, hi in windows:
        matches = []
        for event in episodic.captions.get("30sec", ()):
            if event.timestamp_int[1] > until_time:
                continue
            start = event_time_seconds(event.start_time)
            end = event_time_seconds(event.end_time)
            if start is None or end is None or end < lo or start > hi:
                continue
            if start > lo or end < hi or matches:
                return None
            matches.append(event.doc_id)
        if not matches or not (catalog.get(matches[0]) or {}).get("keyframe_paths"):
            return None
        owners.append(matches[0])
    ids = list(dict.fromkeys(owners))
    if len(ids) > memory.episodic_top_k:
        return None
    episodic.set_query_constraints(constraints)
    memory.index(until_time)
    return QAResult(question=question, answer="", retrieved_items=[], round_history=[], num_rounds=1,
                    selected_doc_ids=ids, selector_reason="unique_visual_time_windows",
                    event_scores={key: dict(score=1.0, score_policy="time_coverage",
                                            score_provenance="explicit_time") for key in ids})
