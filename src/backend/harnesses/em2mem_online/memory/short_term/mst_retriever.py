from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from heapq import nlargest
from typing import Any

from harnesses.em2mem_online.memory.short_term.mst_store import MSTStore
from harnesses.em2mem_online.reasoning.query_constraints import (
    constraint_window,
    constraint_windows,
    overlaps,
    reserve_time_coverage,
    resolve_query_constraints,
    time_fit,
)

from .lexical_index import LexicalIndex
from .lexical_index import _bm25_terms as _bm25_terms

SUMMARY_KWS = [
    "总结",
    "概括",
    "到目前为止",
    "主要发生",
    "整个",
    "全程",
    "summarize",
    "summary",
    "recap",
    "overview",
    "overall",
    "so far",
    "everything so far",
    "what happened so far",
]
SUMMARY_TOP_K = 16
COUNT_KWS = ["一共", "总共", "一共有", "总共有", "多少", "几个", "几次", "几幅", "几张", "count", "how many", "total"]
LOCATION_TRACKING_KWS = [
    "在哪",
    "哪里",
    "哪儿",
    "放哪",
    "放在",
    "位置",
    "where",
    "place",
    "placed",
    "put",
    "left",
    "leave",
]


def _safe_float(value: Any, default: float = 0.0) -> float:
    if value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _is_summary_query(question: str) -> bool:
    text = (question or "").lower()
    return any(keyword.lower() in text for keyword in SUMMARY_KWS)


def _is_location_tracking_query(question: str) -> bool:
    text = (question or "").lower()
    return any(keyword.lower() in text for keyword in LOCATION_TRACKING_KWS)


def _event_text(event: dict[str, Any]) -> str:
    return " ".join(
        str(event.get(key, "") or "")
        for key in (
            "retrieval_text",
            "event_caption_refined",
            "event_caption_fast",
            "event_caption_placeholder",
            "transcript",
        )
    )


def _summary_event_quality(event: dict[str, Any]) -> float:
    text = _event_text(event)
    refined = 1.0 if event.get("event_caption_refined") else 0.0
    diff = min(max(_safe_float(event.get("diff_score")), 0.0), 1.0)
    duration = max(0.0, _safe_float(event.get("end_time")) - _safe_float(event.get("start_time")))
    text_bonus = min(len(text) / 1000.0, 1.0)
    return 0.45 * refined + 0.25 * text_bonus + 0.20 * diff + 0.10 * min(duration / 10.0, 1.0)


def _choose_evenly(indices: list[int], limit: int) -> list[int]:
    if limit <= 0 or not indices:
        return []
    if len(indices) <= limit:
        return list(indices)
    if limit == 1:
        return [indices[0]]
    chosen: list[int] = []
    last_pos = len(indices) - 1
    for i in range(limit):
        pos = round(i * last_pos / (limit - 1))
        value = indices[int(pos)]
        if value not in chosen:
            chosen.append(value)
    for value in indices:
        if len(chosen) >= limit:
            break
        if value not in chosen:
            chosen.append(value)
    return sorted(chosen)


def _continuity_scores(events: list[dict[str, Any]], bm25_scores: list[float], question: str) -> list[float]:
    if not _is_location_tracking_query(question) or not events:
        return [0.0 for _ in events]
    scores = [0.0 for _ in events]
    for index, bm25_score in enumerate(bm25_scores):
        if bm25_score < 0.45:
            continue
        end = _safe_float(events[index].get("end_time"))
        if index + 1 < len(events):
            next_start = _safe_float(events[index + 1].get("start_time"))
            if 0.0 <= next_start - end <= 20.0:
                scores[index + 1] = max(scores[index + 1], bm25_score * 0.75)
        start = _safe_float(events[index].get("start_time"))
        if index > 0:
            prev_end = _safe_float(events[index - 1].get("end_time"))
            if 0.0 <= start - prev_end <= 10.0:
                scores[index - 1] = max(scores[index - 1], bm25_score * 0.35)
    return [round(score, 6) for score in scores]


@dataclass(frozen=True)
class FollowupHints:
    """Validate a binding once per question, independently of candidate count."""
    ranges: tuple
    terms: tuple

    @classmethod
    def parse(cls, context):
        from harnesses.em2mem_online.query.cache_schema import has_valid_binding

        ranges = []
        if context and has_valid_binding(context):
            for window in context.get("referenced_time_ranges") or ():
                start = _safe_float(window.get("start"))
                ranges.append((start, _safe_float(window.get("end"), start)))
        terms = tuple(
            str(entity[key]).lower()
            for entity in context.get("referenced_entities") or () if isinstance(entity, dict)
            for key in ("canonical_name", "name", "entity_key") if entity.get(key)
        )
        return cls(tuple(ranges), terms)

    def score(self, event):
        score = 0.0
        if self.ranges:
            start = _safe_float(event.get("start_time"))
            end = _safe_float(event.get("end_time"), start)
            for left, right in self.ranges:
                if max(start, left) <= min(end, right):
                    return 0.8
                if min(abs(start - right), abs(end - left)) <= 10:
                    score = 0.45
        if self.terms:
            text = str(event.get("retrieval_text", "")).lower()
            if any(term in text for term in self.terms):
                return 0.7
        return score


class MSTRetriever:
    def __init__(self, store: MSTStore, embedding_model=None, semantic_index=None) -> None:
        self.store = store
        self.mst_version = -1
        self._events = ()
        self._active_snapshot = None
        self._bm25_cache_key: tuple[Any, ...] | None = None
        self._bm25_corpus: LexicalIndex | None = None
        self.semantic_index = semantic_index
        if self.semantic_index is None and getattr(store, "session_dir", None) is not None:
            from .semantic_index import enabled, get_index
            if enabled():
                self.semantic_index = get_index(store.session_dir, embedding_model)

    @property
    def events(self):
        return deepcopy(list(self._events))

    def refresh_if_needed(self) -> None:
        state = self.store.get_state()
        version = int(state.get("mst_version", 0) or 0)
        snapshot = self.store._snapshot() if isinstance(self.store, MSTStore) else None
        if version != self.mst_version or snapshot is not self._active_snapshot:
            self._events = snapshot.rows if snapshot else self.store.load_events()
            self._active_snapshot = snapshot
            self._bm25_cache_key = None
            self.mst_version = version
            if self.semantic_index is not None:
                self.semantic_index.prepare(self._events)

    def search(
        self,
        question: str,
        top_k: int = 5,
        cache_context: dict[str, Any] | None = None,
        include_archive: bool = False,
    ) -> list[dict[str, Any]]:
        # Scored rows include nested keyframes, which callers can edit.
        return deepcopy(self._search(question, top_k, cache_context, include_archive))

    def _search(self, question, top_k, cache_context, include_archive):
        # Keep this local: importing online_query at module load can recurse
        # through query_engine back into this retriever.
        from harnesses.em2mem_online.query.cache_schema import has_exact_frame_binding

        if include_archive:
            state = self.store.get_state()
            version = int(state.get("archive_version", state.get("mst_version", 0)) or 0)
            snapshot = self.store._snapshot(archive=True) if isinstance(self.store, MSTStore) else None
            events = snapshot.rows if snapshot else self.store.load_archive_events()
            bm25_cache_key = ("archive", version, len(events), snapshot.generation if snapshot else None)
        else:
            self.refresh_if_needed()
            snapshot = self._active_snapshot
            events = self._events
            bm25_cache_key = ("active", self.mst_version, len(events))
        if not events:
            return []
        cache_context = cache_context or {}
        latest_time = max(_safe_float(event.get("end_time")) for event in events)
        constraints = resolve_query_constraints(question, query_constraints=cache_context.get("query_constraints"), latest=latest_time)
        window = constraint_window(constraints)
        if window:
            events = [event for event in events if overlaps(event.get("start_time"), event.get("end_time"), window)]
            bm25_cache_key = (*bm25_cache_key, tuple(tuple(part) for part in constraint_windows(constraints)))
            if not events:
                return []
        if not window and has_exact_frame_binding(cache_context) and cache_context.get("temporal_relation") == "same_time":
            ranges = cache_context.get("referenced_time_ranges") or []
            events = [event for event in events if any(_safe_float(event.get("start_time")) <= _safe_float(window.get("end"), _safe_float(window.get("start"))) and _safe_float(event.get("end_time")) >= _safe_float(window.get("start")) for window in ranges)]
            bm25_cache_key = (*bm25_cache_key, tuple((_safe_float(window.get("start")), _safe_float(window.get("end"))) for window in ranges))
            if not events:
                return []
        # The original scope is authoritative. "After an event" is not a
        # request for the latest events, even if the search wording says after.
        recent_query = constraints.get("scope") in {"recent", "current"}
        count_query = any(keyword.lower() in (question or "").lower() for keyword in COUNT_KWS)
        summary_query = _is_summary_query(question)
        if summary_query and not count_query:
            return reserve_time_coverage(self._timeline_summary(events, top_k=max(len(events), int(top_k or SUMMARY_TOP_K))), constraint_windows(constraints), max(1, int(top_k or SUMMARY_TOP_K)))
        if self._bm25_cache_key != bm25_cache_key or self._bm25_corpus is None:
            self._bm25_corpus = LexicalIndex.for_events(events, snapshot)
            self._bm25_cache_key = bm25_cache_key
        bm25_values, overlaps_by_event = self._bm25_corpus.scores(question)
        semantic_values = self.semantic_index.scores(question, events) if self.semantic_index is not None else {}
        if self.semantic_index is not None and self.semantic_index.last_search.get("status") in {"not_ready", "partial", "fallback"}:
            self.semantic_index.prepare(self._events if not include_archive else events)
        continuity_values = _continuity_scores(events, bm25_values, question)
        # Most lookups need only a few hits. Preserve stable ordering and
        # materialize detailed diagnostics only after candidate selection.
        hints = FollowupHints.parse(cache_context)
        has_hints = bool(hints.ranges or hints.terms)
        history = constraints.get("scope") == "history"
        candidates = []
        for index, event in enumerate(events):
            lexical = overlaps_by_event[index]
            bm25 = bm25_values[index]
            semantic = semantic_values.get(str(event.get("event_id")), 0.0)
            topic = max(bm25, semantic)
            continuity = continuity_values[index]
            end_time = _safe_float(event.get("end_time"))
            age = max(0.0, latest_time - end_time)
            recency = 1.0 / (1.0 + age / 60.0)
            recency_component = 0.0 if history else recency
            cache_score = hints.score(event) if has_hints else 0.0
            diff = min(max(_safe_float(event.get("diff_score")), 0.0), 1.0)
            if recent_query:
                score = 0.36 * topic + 0.14 * lexical + 0.24 * recency_component + 0.14 * cache_score + 0.08 * continuity + 0.04 * diff
            else:
                score = 0.42 * topic + 0.18 * lexical + 0.16 * recency_component + 0.12 * cache_score + 0.08 * continuity + 0.04 * diff
            candidates.append((round(float(score), 4), end_time, index,
                               recency, recency_component, cache_score, diff))
        if not (window or semantic_values or count_query or summary_query):
            candidates = nlargest(max(1, int(top_k)), candidates, key=lambda row: row[:2])
        scored = []
        for score, _, index, recency, recency_component, cache_score, diff in candidates:
            event = events[index]
            lexical, bm25 = overlaps_by_event[index], bm25_values[index]
            semantic = semantic_values.get(str(event.get("event_id")), 0.0)
            continuity = continuity_values[index]
            item = dict(event)
            item["score"] = score
            item["bm25_score"] = round(float(bm25), 4)
            item["semantic_score"] = round(float(semantic), 4)
            item["semantic_index"] = dict(self.semantic_index.last_search) if self.semantic_index is not None else {"status": "disabled"}
            item["score_policy"] = "short_term_lexical_dense_union" if semantic_values else "short_term_bm25_lexical_recency_cache_continuity"
            item["lexical_score"] = round(float(lexical), 4)
            item["recency_score"] = round(float(recency), 4)
            item["recency_score_component"] = round(float(recency_component), 4)
            if window:
                item["requested_time_score"] = time_fit(event.get("start_time"), event.get("end_time"), window)
            item["cache_score"] = round(float(cache_score), 4)
            item["continuity_score"] = round(float(continuity), 4)
            item["diff_score_component"] = round(float(diff), 4)
            item["source"] = "M_st"
            item["caption_source"] = item.get("caption_source") or ("refined" if item.get("event_caption_refined") else "placeholder")
            scored.append(item)
        scored.sort(key=lambda item: (-float(item.get("score", 0.0)), -float(item.get("end_time", 0.0))))
        if count_query and (recent_query or summary_query):
            limit = max(int(top_k), min(len(scored), 16))
            recent_scored = sorted(scored, key=lambda item: _safe_float(item.get("end_time", 0.0)), reverse=True)[:limit]
            recent_scored.sort(key=lambda item: _safe_float(item.get("start_time", 0.0)))
            return recent_scored
        if summary_query:
            return reserve_time_coverage(self._timeline_summary(events, top_k=max(len(events), int(top_k or SUMMARY_TOP_K))), constraint_windows(constraints), max(1, int(top_k or SUMMARY_TOP_K)))
        limit = max(1, int(top_k))
        if semantic_values:
            # Preserve independently found lexical and semantic candidates;
            # neither path overwrites the other's original scores.
            lexical_ranked = sorted((row for row in scored if row["bm25_score"] > 0), key=lambda row: -row["bm25_score"])
            dense_ranked = sorted((row for row in scored if row["semantic_score"] > 0), key=lambda row: -row["semantic_score"])
            pool = lexical_ranked[:max(1, limit//2)] + dense_ranked[:max(1, limit//2)] + scored
            chosen, seen = [], set()
            for row in pool:
                if row["event_id"] not in seen:
                    chosen.append(row); seen.add(row["event_id"])
                if len(chosen) >= limit:
                    break
            chosen.sort(key=lambda row: -row["score"])
            # Multi-window coverage can still replace a crowded side.
            remainder = [row for row in scored if row["event_id"] not in seen]
            return reserve_time_coverage(chosen + remainder, constraint_windows(constraints), limit)
        return reserve_time_coverage(scored, constraint_windows(constraints), limit)

    def _timeline_summary(self, events: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        by_window: dict[int, list[dict[str, Any]]] = {}
        for event in events:
            start = _safe_float(event.get("start_time"))
            window = int(start // 30.0)
            by_window.setdefault(window, []).append(event)

        representatives: list[dict[str, Any]] = []
        for window in sorted(by_window):
            candidates = sorted(
                by_window[window],
                key=lambda item: (-_summary_event_quality(item), _safe_float(item.get("start_time"))),
            )
            representatives.append(candidates[0])

        if not representatives:
            return []
        latest = max(events, key=lambda item: _safe_float(item.get("end_time")))
        if all(item is not latest for item in representatives):
            representatives.append(latest)
            representatives.sort(key=lambda item: _safe_float(item.get("start_time")))

        limit = max(1, int(top_k or SUMMARY_TOP_K))
        indices = _choose_evenly(list(range(len(representatives))), min(limit, len(representatives)))
        selected = [representatives[idx] for idx in indices]
        out: list[dict[str, Any]] = []
        for rank, event in enumerate(selected):
            item = dict(event)
            item["score"] = round(max(0.0, 1.0 - rank * 0.01), 4)
            item["source"] = "M_st"
            item["summary_timeline_rank"] = rank
            item["summary_timeline_fallback"] = True
            item["score_policy"] = "summary_timeline_coverage_priority"
            item["raw_score"] = None
            item["caption_source"] = item.get("caption_source") or ("refined" if item.get("event_caption_refined") else "placeholder")
            out.append(item)
        return out

    def _cache_context_score(self, event: dict[str, Any], cache_context: dict[str, Any]) -> float:
        return FollowupHints.parse(cache_context or {}).score(event)
