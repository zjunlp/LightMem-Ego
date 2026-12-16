"""Snapshot-local, language-independent lookup over captioned event captures."""
import logging
from dataclasses import dataclass

import numpy as np

from config_values import env_bool
from ..memory.time import event_time_seconds

logger = logging.getLogger(__name__)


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
        chosen.append(max(others, key=complementary))
    return [dict(frames[i], frame_relevance_score=float(scores[i]), frame_score_method="caption_cosine",
                 selection_reason=f"event comparison, subject {subject}") for i in chosen]


def warm_frame_index(engine):
    """Only the background reader may incur extra embedding calls."""
    if not env_bool("EM2MEM_COMPARE_EVENTS", True) or not env_bool("EM2MEM_FRAME_INDEX", True):
        return
    try:
        memory = engine.em2mem_memory
        if getattr(memory.embedding_model, "text_backend", None) == "openai":
            engine.frame_index = FrameIndex.build(engine.evidence_by_doc_id, memory.episodic_memory)
    except Exception as exc:
        logger.warning("Frame preload unavailable (%s), retaining normal frame selection", type(exc).__name__)
