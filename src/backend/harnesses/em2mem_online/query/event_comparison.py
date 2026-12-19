"""Use independent retrieval anchors for two explicitly named events."""
import logging
import re

import numpy as np

from config_values import env_bool
from ..reasoning.query_constraints import constraint_windows

logger = logging.getLogger(__name__)


def comparison_parts(question, constraints):
    """Recognize binary order questions only. Preserve exhaustive/time-bound retrieval."""
    if (constraint_windows(constraints) or constraints.get("summary") or constraints.get("time_explicit")
            or constraints.get("time_parse_incomplete") or constraints.get("requires_current")
            or constraints.get("event_reference") or constraints.get("referenced_time_ranges")
            or re.search(r"所有|每次|几次|全部|同时|没有|是否|\b(?:every|all|both times|not|never)\b", question, re.I)):
        return None
    clause = re.split(r"[？?。；;]", question, maxsplit=1)[0].strip()
    match = re.fullmatch(r".*?先(?:出现|看到|发生|展示)(?:的是|了)?(.+?)[，,]?还是先(?:出现|看到|发生|展示)(?:的是|了)?(.+)", clause)
    if not match:
        match = re.fullmatch(
            r"(?:视频中|视频里|画面中|画面里)?(.+?)(?:和|与|还是)(.+?)(?:的画面)?[，,]?\s*(?:哪一个|哪个|谁|哪一幕)先(?:出现|发生|展示)", clause)
    if not match:
        match = re.fullmatch(r"(?:what|which) (?:came|happened|appeared) first[:,]?\s*(.+?),?\s+or\s+(.+)", clause, re.I)
    if not match:
        return None
    parts = tuple(value.strip(" ，,") for value in match.groups())
    if (parts[0] == parts[1] or any(len(part) < 2 or re.search(
            r"[，,、]|还是|以及|和|与|\b(?:or|and)\b", part, re.I) for part in parts)):
        return None
    return parts


def comparison_vectors(memory, question, constraints):
    if not env_bool("EM2MEM_COMPARE_EVENTS", True):
        return None
    parts = comparison_parts(question, constraints)
    if not parts:
        return None
    model = getattr(memory, "embedding_model", None)
    docs = getattr(memory.episodic_memory, "doc_embeddings", {}).get("30sec")
    if (getattr(model, "text_backend", None) != "openai" or docs is None or len(docs) <= 4
            or not hasattr(model, "encode_queries")):
        return None
    try:
        # Prime the ordinary query too, so both retrieval layers reuse that row.
        return model.encode_queries([question, *parts])[1:]
    except Exception as exc:
        logger.warning("Comparison batch unavailable (%s), using normal retrieval", type(exc).__name__)
        return None


def shortlist(events, episodic, vectors, frame_index=None):
    """Only prune already eligible events. Never introduce out-of-scope documents."""
    if vectors is None or len(events) <= 4:
        return events
    positions = episodic.doc_pos_by_doc_id["30sec"]
    ids = [positions.get(row.get("doc_id")) for row in events]
    if None in ids or len(set(ids)) != len(ids):
        return events
    matrix = episodic.doc_embeddings["30sec"][ids]
    if vectors.shape != (2, matrix.shape[1]):
        return events
    # Dense document rows are unit vectors. Keep the top two alternatives
    # per side, plus the preceding window when a scene spans the boundary.
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms == 0):
        return events
    scores = (vectors / norms) @ matrix.T
    if not np.isfinite(scores).all():
        return events
    keep = {i for i, e in enumerate(events) if e.get("supplemental") or e.get("requirement_support")}
    for side in scores:
        first, second = np.argsort(-side, kind="stable")[:2]
        # Flat or weak rankings do not justify throwing away context.
        if side[first] <= 0 or side[second] <= np.median(side):
            return events
        keep.update((first, second))
        if ids[first] - 1 in ids:
            keep.add(ids.index(ids[first] - 1))
    if frame_index is not None:
        protected = frame_index.comparison_docs(vectors, {e["doc_id"]: pos for e, pos in zip(events, ids)})
        keep.update(i for i, event in enumerate(events) if event["doc_id"] in protected)
    return [event for i, event in enumerate(events) if i in keep]
