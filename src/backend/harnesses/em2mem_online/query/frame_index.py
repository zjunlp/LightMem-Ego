"""Snapshot-local, language-independent lookup over captioned event captures."""
import logging
from dataclasses import dataclass

import numpy as np

from config_values import env_bool
from ..memory.time import event_time_seconds

logger = logging.getLogger(__name__)


def _competitive_floor(scores):
    """Allow a strong runner-up when one outlier would hide an earlier occurrence."""
    best = float(scores.max())
    background = max(0., float(np.median(scores)))
    floor = best - 0.05
    if len(scores) >= 3:
        # Widen only for the top three, within the upper quarter of the
        # distance from background to peak. Keep flat-score safeguards.
        third = float(np.partition(scores, -3)[-3])
        floor = min(floor, max(third, best - (best - background) / 4))
    return max(background + 0.05, floor)


@dataclass(frozen=True)
class FrameIndex:
    keys: tuple
    vectors: np.ndarray

    @classmethod
    def build(cls, catalog, episodic):
        # One path can have two observations at a shot boundary. Preserve both,
        # but count the image only once during retrieval.
        rows = {}
        for doc, event in catalog.items():
            if doc != event.get("doc_id"):
                continue
            for record in event.get("keyframe_captions") or ():
                if not isinstance(record, dict):
                    continue
                path = record.get("path")
                caption = record.get("description") or record.get("caption")
                if isinstance(path, str) and path and isinstance(caption, str) and caption.strip():
                    rows[doc, path, caption.strip()] = None
        if not rows:
            return None
        matrix = episodic.encode_frame_descriptions([text for _, _, text in rows])
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            return None
        return cls(tuple((doc, path) for doc, path, _ in rows), matrix / norms)

    def comparison_docs(self, vectors, eligible):
        """Retain earlier close matches even if a later shot dominates the event synopsis."""
        if vectors.shape != (2, self.vectors.shape[1]):
            return set()
        ids = [i for i, (doc, _) in enumerate(self.keys) if doc in eligible]
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not ids or not np.isfinite(norms).all() or np.any(norms == 0):
            return set()
        keep = set()
        for scores in (vectors / norms) @ self.vectors[ids].T:
            best = float(scores.max())
            if best <= max(0., float(np.median(scores))) + 0.05:
                continue
            candidates = [self.keys[ids[i]][0] for i in np.flatnonzero(scores >= _competitive_floor(scores))]
            keep.add(min(candidates, key=eligible.get))
        return keep

    def choose(self, vectors, frames, events, exists, thumbnail=None):
        """Reserve one strong match per subject, then a distinct supporting view."""
        if vectors.shape != (2, self.vectors.shape[1]):
            return []
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            return []
        spans = {event["evidence_id"]: (event_time_seconds(event.get("start_time")),
                                        event_time_seconds(event.get("end_time")))
                 for event in events if event.get("evidence_id")}
        allowed = {}
        for frame in frames:
            doc = frame.get("evidence_id")
            start, end = spans.get(doc, (None, None))
            ts = event_time_seconds(frame.get("timestamp"))
            if (frame.get("source") == "M_lt" and None not in (start, end, ts)
                    and start <= ts <= end and frame.get("path")):
                allowed[doc, frame["path"]] = frame
        indices = [i for i, key in enumerate(self.keys) if key in allowed]
        if len(indices) < 4:
            return []
        scores = (vectors / norms) @ self.vectors[indices].T
        candidates = [allowed[self.keys[i]] for i in indices]
        times = np.asarray([event_time_seconds(frame["timestamp"]) for frame in candidates])
        thumbnails = {}

        def pixels(i):
            path = candidates[i]["path"]
            if path not in thumbnails:
                thumbnails[path] = thumbnail(path) if thumbnail else None
            return thumbnails[path]

        sides = [_subject_views(n, side, candidates, times, pixels, exists)
                 for n, side in enumerate(scores, start=1)]
        if not all(sides):
            return []
        if (sides[0][0]["path"] == sides[1][0]["path"] or
                sides[0][0]["timestamp"] == sides[1][0]["timestamp"]):
            return []
        return [views[i] for i in range(2) for views in sides if i < len(views)]


def _view_weight(i, scores, times, order, pixels, threshold):
    """Combine caption relevance with temporal support and local shot continuity."""
    near = scores[(np.abs(times - times[i]) <= 4) & (times != times[i])]
    support = np.sort(near)[-2:].mean() if near.size else threshold
    # A caption can persist after a cut. Reward a nearby consistent view
    # without excluding isolated actions or fast camera motion.
    image = pixels(i)
    stability = 0.0
    if image is not None:
        distances = [np.abs(image - pixels(j)).mean() for j in order
                     if 0 < abs(times[j] - times[i]) <= 4 and pixels(j) is not None]
        stability = max(0., 1. - min(distances, default=0.15) / 0.15)
    return scores[i] + 0.5 * support + 0.12 * stability


def _subject_views(subject, scores, frames, times, pixels, exists):
    # Weak or flat caption scores leave the ordinary frame policy intact.
    threshold = max(0.0, float(np.median(scores))) + 0.05
    order = [i for i in np.argsort(-scores, kind="stable")[:24] if scores[i] >= threshold]
    weights = {i: _view_weight(i, scores, times, order, pixels, threshold) for i in order}
    available = [i for i in order if exists(frames[i]["path"])]
    if not available:
        return []
    first = max(available, key=weights.get)
    chosen = [first]

    def complementary(j):
        # Prefer a second look at an earlier phase over a near-identical still.
        same = (pixels(first) is not None and pixels(j) is not None
                and np.abs(pixels(first) - pixels(j)).mean() < 0.035)
        return weights[j] - 0.15 * same + 0.04 * (times[j] < times[first])

    others = [i for i in available if abs(times[i] - times[first]) >= 1]
    if others:
        # Comparison asks which came first. An earlier competitive match in a
        # different event is more informative than another view of the same shot.
        floor = _competitive_floor(scores)
        earlier = [i for i in others if times[i] < times[first]
                   and frames[i]["evidence_id"] != frames[first]["evidence_id"]
                   and scores[i] >= floor]
        chosen.append(min(earlier, key=lambda i: times[i]) if earlier else max(others, key=complementary))
    return [dict(frames[i], frame_relevance_score=float(scores[i]), frame_score_method="caption_cosine",
                 selection_reason=f"event comparison, subject {subject}") for i in chosen]


def _enabled(memory):
    return (env_bool("EM2MEM_COMPARE_EVENTS", True) and env_bool("EM2MEM_FRAME_INDEX", True)
            and getattr(memory.embedding_model, "text_backend", None) == "openai")


def _build_optional(memory, catalog):
    try:
        return FrameIndex.build(catalog, memory.episodic_memory)
    except Exception as exc:
        logger.warning("Frame preload unavailable (%s), retaining normal frame selection", type(exc).__name__)
        return None


def index_with_frames(memory, until_time, evidence):
    """Overlap independent hosted frame embeddings with semantic and episodic indexing."""
    if not _enabled(memory):
        memory.index(until_time)
        return None
    from concurrent.futures import ThreadPoolExecutor

    catalog = {str(e["doc_id"]): e for e in evidence if isinstance(e, dict) and e.get("doc_id")}
    with ThreadPoolExecutor(1, thread_name_prefix="frame-preload") as pool:
        future = pool.submit(_build_optional, memory, catalog)
        memory.index(until_time)
        return future.result()


def warm_frame_index(engine):
    """Also support engines that a foreground query loaded before the background reader."""
    if engine.frame_index is None and _enabled(engine.em2mem_memory):
        engine.frame_index = _build_optional(engine.em2mem_memory, engine.evidence_by_doc_id)
