"""
EM2Memory: unified event-centric memory system.

This version implements:
- multiscale episodic retrieval with dense RAG + graph-aware rerank
- soft-grouped event candidate pool (trigger / antecedent / broader-context)
- LLM event selector over a coarse candidate pool
- semantic memory as support only (not primary event routing)
- visual evidence only for final selected event anchors (keyframes)
"""

import time
import copy
import json
import logging
import math
import os
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Set, Tuple

from PIL import Image

from ..embedding import EmbeddingModel
from ..llm import LLMModel, PromptTemplateManager
from .episodic.EpisodicMemory_rag import CaptionEntryRAG, EpisodicMemoryRAG
from .semantic import SemanticMemory, SemanticTripleEntry
from .utils import QAResult, RetrievedItem, transform_timestamp
from .visual import VisualMemory

logger = logging.getLogger(__name__)


STOPWORDS = {
    "the", "a", "an", "to", "of", "in", "on", "at", "for", "with", "and", "or",
    "is", "are", "was", "were", "be", "been", "being", "do", "did", "does",
    "what", "which", "who", "whom", "when", "where", "why", "how",
    "i", "me", "my", "we", "our", "you", "your", "he", "she", "they", "them",
    "this", "that", "these", "those", "it", "its"
}


def _env_int(name: str, default: int) -> int:
    """Read an integer environment override without making query paths brittle."""
    try:
        return int(os.getenv(name, str(default)) or default)
    except (TypeError, ValueError):
        return default


def _structured_value_to_text(value: Any) -> str:
    """Convert structured visual evidence into compact prompt-safe text."""
    if value is None:
        return ""
    if isinstance(value, str):
        return re.sub(r"\s+", " ", value).strip()
    if isinstance(value, (int, float, bool)):
        return str(value)
    if isinstance(value, dict):
        preferred_keys = (
            "name",
            "label",
            "object",
            "entity",
            "actor",
            "action",
            "attribute",
            "before",
            "after",
            "location",
            "time",
            "confidence",
        )
        parts: List[str] = []
        for key in preferred_keys:
            if key not in value:
                continue
            text = _structured_value_to_text(value.get(key))
            if text:
                parts.append(f"{key}={text}")
        if parts:
            return "; ".join(parts)
        try:
            return json.dumps(value, ensure_ascii=False, default=str)
        except Exception:
            return str(value)
    if isinstance(value, (list, tuple, set)):
        parts = [_structured_value_to_text(item) for item in value]
        return ", ".join(part for part in parts if part)
    return re.sub(r"\s+", " ", str(value)).strip()


def _structured_values_to_list(value: Any, limit: Optional[int] = None) -> List[str]:
    values = value if isinstance(value, (list, tuple, set)) else [value]
    texts = [_structured_value_to_text(item) for item in values]
    texts = [text for text in texts if text]
    return texts[:limit] if limit is not None else texts


class EM2Memory:
    def __init__(
        self,
        embedding_model: EmbeddingModel,
        retriever_llm_model: LLMModel,
        respond_llm_model: Optional[LLMModel] = None,
        prompt_template_manager: Optional[PromptTemplateManager] = None,
        episodic_granularities: Optional[List[str]] = None,
        episodic_cache_tag: Optional[str] = None,
        max_rounds: int = 5,
        max_errors: int = 5,
    ):
        self.embedding_model = embedding_model
        self.retriever_llm_model = retriever_llm_model
        self.respond_llm_model = respond_llm_model or retriever_llm_model
        self.prompt_template_manager = prompt_template_manager or PromptTemplateManager()
        self.max_rounds = max_rounds
        self.max_errors = max_errors

        self.episodic_memory = EpisodicMemoryRAG(
            embedding_model=embedding_model,
            llm_model=retriever_llm_model,
            prompt_template_manager=self.prompt_template_manager,
            granularities=episodic_granularities,
            cache_tag=episodic_cache_tag,
        )
        self.semantic_memory = SemanticMemory(embedding_model=embedding_model)
        self.visual_memory = VisualMemory(embedding_model=embedding_model)

        self.indexed_time: int = 0

        self.episodic_top_k: int = 3
        self.semantic_top_k: int = 10
        self.visual_top_k: int = 3

        # anchor projection weights across granularities
        self.anchor_weight_30s = 1.00
        self.anchor_weight_3min = 0.65
        self.anchor_weight_10min = 0.45
        self.anchor_weight_1h = 0.30

        # soft-group selector pool sizes
        self.selector_global_top_n = 10
        self.selector_trigger_top_n = 4
        self.selector_antecedent_top_n = 4
        self.selector_broader_top_n = 3
        self.selector_max_candidates = 12

    # -----------------------------------------------------
    # query formatting
    # -----------------------------------------------------

    def _build_query_with_time(
        self,
        query: str,
        choices: Optional[Dict[str, str]] = None,
        until_time: Optional[int] = None,
    ) -> str:
        lines = [f"Query: {query}"]
        if until_time is not None:
            lines.append(f"Query Time: {transform_timestamp(str(until_time))}")
            lines.append(
                "Important: Interpret all relative temporal expressions "
                '(e.g. "before", "after", "earlier", "later", "recently", '
                '"a few hours ago", "first", "last") relative to Query Time.'
            )
        if choices:
            choices_str = " ".join(f"({k}) {v}" for k, v in sorted(choices.items()))
            lines.append(f"Choices: {choices_str}")
        return "\n".join(lines)

    # -----------------------------------------------------
    # loading
    # -----------------------------------------------------

    def load_episodic_captions(
        self,
        caption_files: Optional[Dict[str, str]] = None,
        caption_data: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    ) -> None:
        if caption_files:
            self.episodic_memory.load_captions_from_files(caption_files)
        if caption_data:
            self.episodic_memory.load_captions_from_data(caption_data)

    def load_episodic_sidecar(
        self,
        triplet_files: Optional[Dict[str, str]] = None,
        graph_files: Optional[Dict[str, str]] = None,
        triplet_data: Optional[Dict[str, Dict[str, Any]]] = None,
        graph_data: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        if triplet_files or graph_files:
            self.episodic_memory.load_sidecar_from_files(
                triplet_files=triplet_files,
                graph_files=graph_files,
            )
        if triplet_data or graph_data:
            self.episodic_memory.load_sidecar_from_data(
                triplet_data=triplet_data,
                graph_data=graph_data,
            )

    def load_semantic_triples(
        self,
        file_path: Optional[str] = None,
        data: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> None:
        if file_path:
            self.semantic_memory.load_triples_from_file(file_path)
        if data:
            self.semantic_memory.load_triples_from_data(data)

    def load_visual_clips(
        self,
        embeddings_path: Optional[str] = None,
        clips_path: Optional[str] = None,
        clips_data: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        if embeddings_path:
            self.visual_memory.load_embeddings_from_file(embeddings_path)
        if clips_path:
            self.visual_memory.load_clips_from_file(clips_path)
        if clips_data:
            self.visual_memory.load_clips_from_data(clips_data)

    def prepare_episodic_dense_index(self, force_rebuild: bool = False) -> None:
        if hasattr(self.episodic_memory, "build_dense_index"):
            self.episodic_memory.build_dense_index(force_rebuild=force_rebuild)

    # -----------------------------------------------------
    # indexing
    # -----------------------------------------------------

    def index(self, until_time: int) -> None:
        logger.info(f"Indexing all memories up to {transform_timestamp(str(until_time))}")

        # Only the immutable document vectors may be built off-thread.
        # Time-filtered indices belong to the calling query's context.
        hosted = getattr(getattr(self, "embedding_model", None), "text_backend", None) == "openai"
        if hosted and not self.episodic_memory.dense_index_built:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=1) as pool:
                documents = pool.submit(self.prepare_episodic_dense_index)
                self.semantic_memory.index(until_time)
                documents.result()
            self.episodic_memory.index(until_time)
        else:
            self.prepare_episodic_dense_index()
            self.episodic_memory.index(until_time)
            self.semantic_memory.index(until_time)
        self.visual_memory.index(until_time)
        self.indexed_time = until_time
        logger.info("Indexing complete for all memory types")

    # -----------------------------------------------------
    # helpers
    # -----------------------------------------------------

    def _tokenize(self, text: str) -> Set[str]:
        toks = re.findall(r"[a-zA-Z0-9_/-]+", str(text).lower())
        tokens = {t for t in toks if len(t) > 1 and t not in STOPWORDS}
        for run in re.findall(r"[\u3400-\u9fff]+", str(text)):
            tokens.update(run[i:i + 2] for i in range(max(1, len(run) - 1)))
        return tokens

    def _normalize_dict(self, score_map: Dict[str, float]) -> Dict[str, float]:
        if not score_map:
            return {}
        # A missing/zero signal remains zero, including singleton pools.
        # Use an absolute, pool-independent mapping for accumulated scores.
        return {k: max(0.0, float(v)) / (1.0 + max(0.0, float(v))) for k, v in score_map.items()}

    def _episodic_weight_for_granularity(self, granularity: str) -> float:
        if granularity == "30sec":
            return self.anchor_weight_30s
        if granularity == "3min":
            return self.anchor_weight_3min
        if granularity == "10min":
            return self.anchor_weight_10min
        if granularity == "1h":
            return self.anchor_weight_1h
        return 0.30

    def _parse_timestamp_int(self, ts: int) -> Tuple[int, int, int, int]:
        ts_str = str(ts)
        day = int(ts_str[0])
        hh = int(ts_str[1:3])
        mm = int(ts_str[3:5])
        ss = int(ts_str[5:7])
        return day, hh, mm, ss

    def _timestamp_to_seconds(self, ts: int) -> int:
        day, hh, mm, ss = self._parse_timestamp_int(ts)
        return day * 86400 + hh * 3600 + mm * 60 + ss

    def _entry_center_seconds(self, entry: CaptionEntryRAG) -> float:
        start_ts, end_ts = entry.timestamp_int
        return 0.5 * (self._timestamp_to_seconds(start_ts) + self._timestamp_to_seconds(end_ts))

    def _overlap_ratio(self, a: Set[str], b: Set[str]) -> float:
        if not a or not b:
            return 0.0
        return len(a & b) / max(1, len(a))

    def _event_tokens(self, doc_id: str) -> Set[str]:
        toks: Set[str] = set()
        entry = self.episodic_memory.get_caption_by_doc_id(doc_id, "30sec")
        if entry is None:
            return toks
        toks.update(self._tokenize(entry.text))
        toks.update(self._tokenize(entry.visual_summary))
        for line in entry.metadata.get("critical_speech_lines", []) or []:
            toks.update(self._tokenize(str(line)))

        for tri in self.episodic_memory.get_triplets_by_doc_id(doc_id, "30sec")[:8]:
            if isinstance(tri, list) and len(tri) == 3:
                toks.update(self._tokenize(" ".join(map(str, tri))))

        visual_entry = self.visual_memory.get_clip_by_doc_id(doc_id)
        if visual_entry is not None:
            toks.update(self._tokenize(getattr(visual_entry, "keyframe_caption", "")))
            scene_summary = getattr(visual_entry, "scene_summary", {}) or {}
            if isinstance(scene_summary, dict):
                toks.update(self._tokenize(json.dumps(scene_summary, ensure_ascii=False)))
            for obj in getattr(visual_entry, "visual_objects", []) or []:
                toks.update(self._tokenize(str(obj)))

        return toks

    def _project_episodic_candidates_to_30s(
        self,
        candidates: List[Tuple[CaptionEntryRAG, float]],
        query: str = "",
    ) -> Dict[str, float]:
        if query:
            return self.episodic_memory._project_ranked_candidates_to_30s(query, candidates)
        projected = defaultdict(float)
        if not candidates:
            return projected

        for rank, (entry, score) in enumerate(candidates):
            rank_bonus = 1.0 / (rank + 1)
            base = float(score) * rank_bonus * self._episodic_weight_for_granularity(entry.granularity)
            target_doc_ids = self.episodic_memory.expand_entry_to_30s_doc_ids(entry)
            target_doc_ids = [
                doc_id for doc_id in target_doc_ids
                if self.episodic_memory.get_caption_by_doc_id(doc_id, "30sec") is not None
            ]
            if not target_doc_ids:
                continue
            denom = math.sqrt(len(target_doc_ids))
            for doc_id in target_doc_ids:
                projected[doc_id] += base / denom
        return projected

    def _project_semantic_to_30s(
        self,
        semantic_entries: List[SemanticTripleEntry],
    ) -> Tuple[Dict[str, float], Dict[str, List[SemanticTripleEntry]]]:
        projected = defaultdict(float)
        support_map: Dict[str, List[SemanticTripleEntry]] = defaultdict(list)
        if not semantic_entries:
            return projected, support_map

        for rank, entry in enumerate(semantic_entries):
            candidate_roots = (
                list(getattr(entry, "provenance_root_ids", []) or [])
                or list(getattr(entry, "source_doc_ids", []) or [])
                or list(entry.evidence_event_ids or [])
            )
            if not candidate_roots:
                continue

            rank_bonus = 1.0 / (rank + 1)
            support_factor = 1.0 + 0.15 * min(int(entry.support_count), 5)
            conf_factor = 0.7 + 0.3 * float(entry.confidence)
            base = rank_bonus * support_factor * conf_factor

            valid_doc_ids: List[str] = []
            for root_id in candidate_roots:
                if self.episodic_memory.get_caption_by_doc_id(root_id, "30sec") is not None:
                    valid_doc_ids.append(root_id)
                    continue
                root_entry = self.episodic_memory.get_caption_by_doc_id(root_id, granularity=None)
                if root_entry is not None:
                    valid_doc_ids.extend(self.episodic_memory.expand_entry_to_30s_doc_ids(root_entry))

            valid_doc_ids = [
                doc_id for doc_id in dict.fromkeys(valid_doc_ids)
                if self.episodic_memory.get_caption_by_doc_id(doc_id, "30sec") is not None
            ]
            if not valid_doc_ids:
                continue

            denom = math.sqrt(len(valid_doc_ids))
            for doc_id in valid_doc_ids:
                projected[doc_id] += base / denom
                support_map[doc_id].append(entry)

        return projected, support_map

    def _build_semantic_context(self, semantic_entries: List[SemanticTripleEntry], top_n: int = 5) -> str:
        if not semantic_entries:
            return ""
        lines = ["Semantic Facts:"]
        for entry in semantic_entries[:top_n]:
            lines.append(f"- {entry.to_display_str()}")
        return "\n".join(lines)

    def _build_event_packet(
        self,
        doc_id: str,
        score: float,
        supporting_facts: Optional[List[SemanticTripleEntry]] = None,
    ) -> str:
        entry = self.episodic_memory.get_caption_by_doc_id(doc_id, "30sec")
        if entry is None:
            return ""

        visual_entry = self.visual_memory.get_clip_by_doc_id(doc_id)
        triplets = self.episodic_memory.get_triplets_by_doc_id(doc_id, "30sec")
        supporting_facts = supporting_facts or []
        parent_3min = None
        if hasattr(self.episodic_memory, "get_parent_caption"):
            parent_3min = self.episodic_memory.get_parent_caption(doc_id, "3min")

        lines = []
        lines.append(f"Event Anchor: {doc_id}")
        lines.append(f"Relevance Score: {score:.4f}")
        lines.append(entry.to_display_str(include_visual_summary=True))

        critical_lines = list(entry.metadata.get("critical_speech_lines", []) or [])
        if critical_lines:
            lines.append("Critical Speech:")
            for line in critical_lines[:3]:
                if str(line).strip():
                    lines.append(f"- {line}")

        if parent_3min is not None and parent_3min.doc_id != doc_id:
            p_start, p_end = parent_3min.timestamp_int
            lines.append(
                f"3min Context [{transform_timestamp(str(p_start))} - {transform_timestamp(str(p_end))}]: {parent_3min.text}"
            )
            if parent_3min.visual_summary:
                lines.append(f"3min Visual: {parent_3min.visual_summary}")
            parent_critical_lines = list(parent_3min.metadata.get("critical_speech_lines", []) or [])
            if parent_critical_lines:
                lines.append("3min Critical Speech:")
                for line in parent_critical_lines[:3]:
                    if str(line).strip():
                        lines.append(f"- {line}")

        if visual_entry is not None:
            if getattr(visual_entry, "keyframe_caption", ""):
                lines.append(f"Keyframe Caption: {visual_entry.keyframe_caption}")
            visual_objects = getattr(visual_entry, "visual_objects", []) or []
            visual_object_texts = _structured_values_to_list(visual_objects, limit=8)
            if visual_object_texts:
                lines.append("Visual Objects: " + ", ".join(visual_object_texts))
            scene_summary = getattr(visual_entry, "scene_summary", {}) or {}
            if isinstance(scene_summary, dict):
                dominant_scene = scene_summary.get("dominant_scene", "")
                if dominant_scene:
                    lines.append(f"Scene: {dominant_scene}")

        if triplets:
            lines.append("Episodic Triplets:")
            for tri in triplets[:6]:
                if isinstance(tri, list) and len(tri) == 3:
                    lines.append(f"- ({tri[0]}, {tri[1]}, {tri[2]})")

        if supporting_facts:
            lines.append("Supporting Semantic Facts:")
            for fact in supporting_facts[:3]:
                lines.append(f"- {fact.to_display_str()}")

        return "\n".join(lines)

    def _build_round_history(
        self,
        query: str,
        top_doc_ids: List[str],
        semantic_entries: List[SemanticTripleEntry],
    ) -> List[Dict[str, Any]]:
        return [{
            "round_num": 1,
            "decision": "search",
            "memory_type": "episodic+semantic",
            "search_query": query,
            "retrieved_content": (
                f"Top events: {top_doc_ids}\n"
                f"Top semantic facts: {[e.id for e in semantic_entries[:5]]}"
            ),
        }]

    def _render_retrieved_items_for_qa(self, retrieved_items: List[RetrievedItem]) -> List[Dict[str, Any]]:
        messages = []
        for item in retrieved_items:
            if item.memory_type in ("episodic", "semantic"):
                messages.append({"type": "text", "text": item.content})
            elif item.memory_type == "visual":
                if isinstance(item.content, list):
                    for img in item.content:
                        if isinstance(img, Image.Image):
                            messages.append({"type": "image", "image": img})
                        elif isinstance(img, dict) and "image" in img:
                            messages.append({"type": "image", "image": img["image"]})
        return messages

    # -----------------------------------------------------
    # soft-group selector
    # -----------------------------------------------------

    def _compute_event_role_scores(
        self,
        query: str,
        episodic_norm: Dict[str, float],
        semantic_norm: Dict[str, float],
        semantic_support_map: Dict[str, List[SemanticTripleEntry]],
    ) -> Dict[str, Dict[str, float]]:
        if not episodic_norm:
            return {}

        query_tokens = self._tokenize(query)
        seed_doc_ids = [doc_id for doc_id, _ in sorted(episodic_norm.items(), key=lambda x: -x[1])[:3]]
        seed_entries = [self.episodic_memory.get_caption_by_doc_id(doc_id, "30sec") for doc_id in seed_doc_ids]
        seed_entries = [e for e in seed_entries if e is not None]
        seed_tokens = {doc_id: self._event_tokens(doc_id) for doc_id in seed_doc_ids}
        seed_centers = {
            doc_id: self._entry_center_seconds(self.episodic_memory.get_caption_by_doc_id(doc_id, "30sec"))
            for doc_id in seed_doc_ids
            if self.episodic_memory.get_caption_by_doc_id(doc_id, "30sec") is not None
        }

        trigger_centroid = 0.0
        if seed_centers:
            trigger_centroid = sum(seed_centers.values()) / len(seed_centers)
        earliest_seed = min(seed_centers.values()) if seed_centers else None

        parent_counts: Dict[str, int] = defaultdict(int)
        for doc_id in episodic_norm:
            parent = None
            if hasattr(self.episodic_memory, "get_parent_caption"):
                parent = self.episodic_memory.get_parent_caption(doc_id, "3min")
            if parent is not None:
                parent_counts[parent.doc_id] += 1

        role_scores: Dict[str, Dict[str, float]] = {}
        for doc_id, ep_score in episodic_norm.items():
            entry = self.episodic_memory.get_caption_by_doc_id(doc_id, "30sec")
            if entry is None:
                continue

            center_sec = self._entry_center_seconds(entry)
            toks = self._event_tokens(doc_id)
            query_overlap = self._overlap_ratio(query_tokens, toks)
            seed_overlap = 0.0
            if seed_tokens:
                seed_overlap = max(self._overlap_ratio(toks, x) for x in seed_tokens.values())

            if trigger_centroid > 0.0:
                delta = abs(center_sec - trigger_centroid)
                temporal_proximity = math.exp(-delta / 600.0)
            else:
                temporal_proximity = 0.0
            trigger_score = 0.60 * ep_score + 0.20 * query_overlap + 0.20 * temporal_proximity

            earlierness = 0.0
            if earliest_seed is not None and center_sec < earliest_seed:
                gap = earliest_seed - center_sec
                earlierness = min(1.0, gap / 1800.0)
            support_presence = 1.0 if semantic_support_map.get(doc_id) else 0.0
            antecedent_score = 0.45 * earlierness + 0.35 * seed_overlap + 0.20 * support_presence

            broader_score = 0.0
            parent = None
            if hasattr(self.episodic_memory, "get_parent_caption"):
                parent = self.episodic_memory.get_parent_caption(doc_id, "3min")
            if parent is not None:
                coverage = parent_counts.get(parent.doc_id, 0)
                broader_coverage = min(1.0, coverage / 3.0)
                broader_score = 0.60 * broader_coverage + 0.25 * query_overlap + 0.15 * ep_score

            role_scores[doc_id] = {
                "trigger": float(trigger_score),
                "antecedent": float(antecedent_score),
                "broader": float(broader_score),
                "semantic": float(semantic_norm.get(doc_id, 0.0)),
            }

        for role_name in ["trigger", "antecedent", "broader", "semantic"]:
            normed = self._normalize_dict({k: v[role_name] for k, v in role_scores.items()})
            for doc_id in role_scores:
                role_scores[doc_id][role_name] = normed.get(doc_id, 0.0)

        return role_scores

    def _build_event_selector_candidates(
        self,
        query: str,
        episodic_norm: Dict[str, float],
        semantic_norm: Dict[str, float],
        semantic_support_map: Dict[str, List[SemanticTripleEntry]],
    ) -> List[Dict[str, Any]]:
        from harnesses.em2mem_online.reasoning.query_constraints import resolve_query_constraints, constraint_windows, reserve_time_coverage
        from harnesses.em2mem_online.retrieval.evidence_coverage import select_coverage
        constraints = resolve_query_constraints(query, query_constraints=getattr(
            getattr(self.episodic_memory, "_thread_local", None), "query_constraints", None))
        overview = constraints.get("summary")
        if overview:
            # Overview coverage must consider the already indexed prefix, not
            # just the dense top-k. Never inspect later loaded captions.
            prefix = self.episodic_memory._get_thread_prefix_size("30sec") if hasattr(self.episodic_memory, "_get_thread_prefix_size") else 0
            available = getattr(self.episodic_memory, "captions", {}).get("30sec", [])[:prefix]
            episodic_norm = dict(episodic_norm)
            for entry in available:
                if self.episodic_memory._matches_requested_time(entry):
                    episodic_norm.setdefault(entry.doc_id, 0.0)
        role_scores = self._compute_event_role_scores(
            query=query,
            episodic_norm=episodic_norm,
            semantic_norm=semantic_norm,
            semantic_support_map=semantic_support_map,
        )
        if not role_scores:
            return []

        global_sorted = [doc_id for doc_id, _ in sorted(episodic_norm.items(), key=lambda x: -x[1])[: self.selector_global_top_n]]
        trigger_sorted = [doc_id for doc_id, _ in sorted(role_scores.items(), key=lambda x: -x[1]["trigger"])[: self.selector_trigger_top_n]]
        antecedent_sorted = [doc_id for doc_id, _ in sorted(role_scores.items(), key=lambda x: -x[1]["antecedent"])[: self.selector_antecedent_top_n]]
        broader_sorted = [doc_id for doc_id, _ in sorted(role_scores.items(), key=lambda x: -x[1]["broader"])[: self.selector_broader_top_n]]

        ordered_doc_ids: List[str] = []
        windows = constraint_windows(constraints)
        # Window representatives enter the selector pool before role/global
        # truncation. Projected coarse events may otherwise hide a late side.
        if len(windows) > 1:
            pool = []
            for doc_id in sorted(episodic_norm, key=lambda d: -episodic_norm[d]):
                entry = self.episodic_memory.get_caption_by_doc_id(doc_id, "30sec")
                if entry is not None and self.episodic_memory._matches_requested_time(entry):
                    pool.append({"doc_id": doc_id, "start_time": entry.start_time, "end_time": entry.end_time})
            ordered_doc_ids.extend(item["doc_id"] for item in reserve_time_coverage(pool, windows, min(len(windows), self.selector_max_candidates)))
        if overview:
            # Coverage may add candidates, but it must not consume the slots
            # needed by the strongest retrieval results. State labels are only
            # approximate and are often missing from otherwise good narratives.
            primary = sorted(episodic_norm, key=lambda doc: -episodic_norm[doc])
            primary_count = min(getattr(self, "episodic_top_k", self.selector_global_top_n), self.selector_max_candidates)
            primary_additions = [doc for doc in primary[:primary_count] if doc not in ordered_doc_ids]
            ordered_doc_ids.extend(primary_additions[:max(0, self.selector_max_candidates - len(ordered_doc_ids))])
            timeline = []
            for doc_id in episodic_norm:
                entry = self.episodic_memory.get_caption_by_doc_id(doc_id, "30sec")
                if entry is not None:
                    timeline.append({"doc_id": doc_id, "start_time": transform_timestamp(str(entry.timestamp_int[0])),
                                     "caption": entry.text, "visual_summary": entry.visual_summary,
                                     "metadata": entry.metadata, "score": episodic_norm[doc_id]})
            remaining = self.selector_max_candidates - len(ordered_doc_ids)
            # Rank the coverage alternatives before removing duplicates, so a
            # primary event does not use the remaining allowance twice.
            coverage = select_coverage(query, timeline, min(len(timeline), max(2, remaining + len(ordered_doc_ids))))
            alternatives = [item["doc_id"] for item in coverage if item["doc_id"] not in ordered_doc_ids]
            ordered_doc_ids.extend(alternatives[:max(0, remaining)])
        for group in [global_sorted, trigger_sorted, antecedent_sorted, broader_sorted]:
            for doc_id in group:
                if len(ordered_doc_ids) >= self.selector_max_candidates:
                    break
                if doc_id not in ordered_doc_ids:
                    ordered_doc_ids.append(doc_id)
                if len(ordered_doc_ids) >= self.selector_max_candidates:
                    break
            if len(ordered_doc_ids) >= self.selector_max_candidates:
                break

        logger.info(
            "Selector pool groups | global=%s | trigger=%s | antecedent=%s | broader=%s",
            global_sorted,
            trigger_sorted,
            antecedent_sorted,
            broader_sorted,
        )

        candidates: List[Dict[str, Any]] = []
        for idx, doc_id in enumerate(ordered_doc_ids, start=1):
            entry = self.episodic_memory.get_caption_by_doc_id(doc_id, "30sec")
            if entry is None or not self.episodic_memory._matches_requested_time(entry):
                continue
            parent = None
            if hasattr(self.episodic_memory, "get_parent_caption"):
                parent = self.episodic_memory.get_parent_caption(doc_id, "3min")
            triplets = self.episodic_memory.get_triplets_by_doc_id(doc_id, "30sec")[:4]
            support_facts = semantic_support_map.get(doc_id, [])[:2]
            primary_role = max(
                ["trigger", "antecedent", "broader"],
                key=lambda r: role_scores[doc_id].get(r, 0.0),
            )

            visual_entry = self.visual_memory.get_clip_by_doc_id(doc_id)
            candidates.append({
                "index": idx,
                "doc_id": doc_id,
                "start_time": transform_timestamp(str(entry.timestamp_int[0])),
                "end_time": transform_timestamp(str(entry.timestamp_int[1])),
                "caption": entry.text,
                "visual_summary": entry.visual_summary,
                "metadata": entry.metadata,
                "critical_speech_lines": list(entry.metadata.get("critical_speech_lines", []) or [])[:4],
                "episodic_score": round(float(episodic_norm.get(doc_id, 0.0)), 4),
                "semantic_score": round(float(semantic_norm.get(doc_id, 0.0)), 4),
                "trigger_score": round(float(role_scores[doc_id].get("trigger", 0.0)), 4),
                "antecedent_score": round(float(role_scores[doc_id].get("antecedent", 0.0)), 4),
                "broader_score": round(float(role_scores[doc_id].get("broader", 0.0)), 4),
                "primary_role": primary_role,
                "triplets": triplets,
                "keyframe_caption": getattr(visual_entry, "keyframe_caption", "") if visual_entry is not None else "",
                "parent_3min_doc_id": parent.doc_id if parent is not None else None,
                "parent_3min_caption": parent.text if parent is not None else "",
                "parent_3min_visual_summary": parent.visual_summary if parent is not None else "",
                "parent_3min_critical_speech": list(parent.metadata.get("critical_speech_lines", []) or [])[:4] if parent is not None else [],
                "semantic_support": [fact.to_display_str() for fact in support_facts],
            })

        return candidates

    def _parse_event_selector_response(
        self,
        response: str,
        valid_doc_ids: List[str],
        num_candidates: int,
    ) -> List[str]:
        valid_doc_id_set = set(valid_doc_ids)
        selected: List[str] = []

        try:
            json_match = re.search(r"\{.*\}|\[.*\]", response, re.DOTALL)
            if json_match:
                parsed = json.loads(json_match.group())
            else:
                parsed = json.loads(response)

            if isinstance(parsed, dict):
                for key in ["selected_doc_ids", "doc_ids", "selected"]:
                    if key in parsed and isinstance(parsed[key], list):
                        for x in parsed[key]:
                            if isinstance(x, str) and x in valid_doc_id_set and x not in selected:
                                selected.append(x)
                for key in ["selected_indices", "indices"]:
                    if key in parsed and isinstance(parsed[key], list):
                        for x in parsed[key]:
                            try:
                                idx = int(x)
                            except Exception:
                                continue
                            if 1 <= idx <= len(valid_doc_ids):
                                doc_id = valid_doc_ids[idx - 1]
                                if doc_id not in selected:
                                    selected.append(doc_id)
            elif isinstance(parsed, list):
                for x in parsed:
                    if isinstance(x, str) and x in valid_doc_id_set and x not in selected:
                        selected.append(x)
                    else:
                        try:
                            idx = int(x)
                        except Exception:
                            continue
                        if 1 <= idx <= len(valid_doc_ids):
                            doc_id = valid_doc_ids[idx - 1]
                            if doc_id not in selected:
                                selected.append(doc_id)
        except Exception:
            pass

        if not selected:
            for doc_id in re.findall(r"DAY\d_[0-9]{8}_[0-9]{8}(?:_[A-Za-z0-9]+)?", response):
                if doc_id in valid_doc_id_set and doc_id not in selected:
                    selected.append(doc_id)

        if not selected:
            for m in re.findall(r"\b(?:candidate|index|idx)?\s*#?\s*(\d{1,2})\b", response, re.IGNORECASE):
                try:
                    idx = int(m)
                except Exception:
                    continue
                if 1 <= idx <= num_candidates:
                    doc_id = valid_doc_ids[idx - 1]
                    if doc_id not in selected:
                        selected.append(doc_id)

        return selected

    def _extract_selector_reason(self, response: str) -> str:
        try:
            json_match = re.search(r"\{.*\}|\[.*\]", response, re.DOTALL)
            parsed = json.loads(json_match.group()) if json_match else json.loads(response)
            if isinstance(parsed, dict):
                for key in ["reason", "rationale", "summary", "explanation"]:
                    value = parsed.get(key)
                    if isinstance(value, str) and value.strip():
                        return value.strip()
        except Exception:
            pass
        response = str(response).strip()
        return response[:2000] if response else ""

    def _extract_selector_metadata(self, response: str) -> Dict[str, str]:
        meta = {"question_family": "", "reason": ""}
        try:
            json_match = re.search(r"\{.*\}|\[.*\]", response, re.DOTALL)
            parsed = json.loads(json_match.group()) if json_match else json.loads(response)
            if isinstance(parsed, dict):
                qf = parsed.get("question_family", "")
                if isinstance(qf, str):
                    meta["question_family"] = qf.strip()
                for key in ["reason", "rationale", "summary", "explanation"]:
                    value = parsed.get(key)
                    if isinstance(value, str) and value.strip():
                        meta["reason"] = value.strip()
                        break
        except Exception:
            pass
        return meta

    @staticmethod
    def _retain_retrieval_alternative(selected, candidates, limit):
        """Retain one independently ranked alternative to a single LLM choice.

        This pool already passed session, cutoff and requested-time checks.
        Scores and the selected order are preserved; there is no extra model call.
        """
        selected = list(selected)[:max(0,limit)]
        if len(selected) != 1 or limit < 2:
            return selected, None
        alternatives = [candidate for candidate in candidates if candidate.get("doc_id") not in selected
                        and float(candidate.get("episodic_score") or 0) > 0]
        if not alternatives:
            return selected, None
        alternative = max(alternatives, key=lambda item: float(item.get("episodic_score") or 0))["doc_id"]
        return selected + [alternative], alternative

    def _select_top_events_with_llm(
        self,
        query: str,
        choices: Optional[Dict[str, str]],
        until_time: Optional[int],
        selector_candidates: List[Dict[str, Any]],
        final_top_k: int,
    ) -> Tuple[List[str], str]:
        if not selector_candidates:
            return [], ""
        if os.getenv("EM2MEM_LLM_EVENT_SELECTOR_ENABLED", "1").strip().lower() in {"0", "false", "no", "off"}:
            # Keep the existing retrieval scores and event budget when the
            # optional API reranker is disabled (e.g. during a live demo).
            ranked = sorted(selector_candidates, key=lambda candidate: -float(candidate.get("episodic_score") or 0))
            return [candidate["doc_id"] for candidate in ranked[:max(0, final_top_k)]], (
                "LLM event selector disabled; using existing episodic retrieval score ranking."
            )
        if len(selector_candidates) <= final_top_k:
            return [c["doc_id"] for c in selector_candidates], "Selector shortcut: number of candidates <= final_top_k."

        query_with_time = self._build_query_with_time(query=query, choices=choices, until_time=until_time)

        # Scores have already determined the candidate pool.  The selector needs
        # evidence, not five nearly identical score fields per candidate.  Parent
        # context is shared because neighbouring 30-second anchors frequently
        # point to the same 3-minute event.
        parent_contexts: Dict[str, Dict[str, Any]] = {}
        compact_candidates: List[Dict[str, Any]] = []
        for candidate in selector_candidates:
            parent_id = str(candidate.get("parent_3min_doc_id") or "")
            if parent_id and parent_id not in parent_contexts:
                parent = {
                    "caption": candidate.get("parent_3min_caption") or "",
                    "visual": candidate.get("parent_3min_visual_summary") or "",
                    "speech": candidate.get("parent_3min_critical_speech") or [],
                }
                parent_contexts[parent_id] = {key: value for key, value in parent.items() if value}

            evidence = {
                "caption": candidate.get("caption") or "",
                "visual": candidate.get("visual_summary") or "",
                "keyframe": candidate.get("keyframe_caption") or "",
                "speech": candidate.get("critical_speech_lines") or [],
                "triplets": candidate.get("triplets") or [],
                "semantic": candidate.get("semantic_support") or [],
            }
            compact = {
                "i": candidate.get("index"),
                "id": candidate.get("doc_id"),
                "time": f"{candidate.get('start_time')} - {candidate.get('end_time')}",
                "role": candidate.get("primary_role"),
                "evidence": {key: value for key, value in evidence.items() if value},
            }
            if parent_id:
                compact["parent"] = parent_id
            compact_candidates.append(compact)

        prompt = [
            {
                "role": "system",
                "content": (
                    "Select the smallest complementary set of long-video events that directly answers the question. "
                    "Use explicit predicate-aligned evidence over topical proximity, and return only valid indices. "
                    "Enforce time words strictly. For actor, source, participation, plan, ownership, contents, "
                    "identity, purpose, or attribute questions, select direct grounding rather than nearby context. "
                    "For source questions require an earlier location or transfer; for plans require an explicit "
                    "commitment; for habits prefer repeated evidence; never infer these from presence alone. "
                    "Avoid near-duplicate events. Parent contexts are shared by the parent id in each candidate."
                    " For comparisons, include direct evidence for EACH compared action, even when they occur in different periods. "
                    "If an action recurs both before and after the other action, preserve evidence for both phases; do not silently select only one. "
                    "For whole-video summaries include the beginning, major state changes, and the latest available period. "
                    "A cluster of recent repetitive events is not a complete timeline."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"{query_with_time}\n\n"
                    f"Shared parent context: {json.dumps(parent_contexts, ensure_ascii=False, separators=(',', ':'))}\n"
                    f"Candidates: {json.dumps(compact_candidates, ensure_ascii=False, separators=(',', ':'))}\n\n"
                    f"Select at most {final_top_k} candidates. Return ONLY {{\"selected_indices\":[..]}}."
                ),
            },
        ]

        try:
            # Selector/rerank uses the retrieval client, which is configured
            # for the external OpenAI-compatible endpoint. Final answer
            # generation remains on respond_llm_model (local Qwen).
            response = self.retriever_llm_model.generate(prompt)
            logger.info("LLM event selector raw response: %s", response)
        except Exception as e:
            logger.error(f"LLM event selector failed: {e}")
            return [], ""

        valid_doc_ids = [c["doc_id"] for c in selector_candidates]
        selected = self._parse_event_selector_response(
            response=response,
            valid_doc_ids=valid_doc_ids,
            num_candidates=len(selector_candidates),
        )
        meta = self._extract_selector_metadata(response)
        logger.info("LLM event selector question_family: %s", meta.get("question_family", ""))
        selector_reason = self._extract_selector_reason(response)
        return selected[:final_top_k], selector_reason

    # -----------------------------------------------------
    # direct fusion answer pipeline
    # -----------------------------------------------------

    # def answer(
    #     self,
    #     query: str,
    #     choices: Optional[Dict[str, str]] = None,
    #     until_time: Optional[int] = None,
    # ) -> QAResult:
    #     if until_time and until_time > self.indexed_time:
    #         self.index(until_time)

    #     full_query = self._build_query_with_time(
    #         query=query,
    #         choices=choices,
    #         until_time=until_time,
    #     )

    #     episodic_ranked = self.episodic_memory.retrieve_ranked(
    #         query=query,
    #         top_k_per_granularity={
    #             "30sec": max(self.episodic_top_k * 4, 10),
    #             "3min": max(self.episodic_top_k * 3, 6),
    #             "10min": max(self.episodic_top_k * 2, 5),
    #             "1h": max(self.episodic_top_k, 3),
    #         },
    #         dedup_by_doc_id=True,
    #     )
    #     semantic_entries = self.semantic_memory.retrieve(
    #         query=query,
    #         top_k=max(self.semantic_top_k, self.episodic_top_k * 3),
    #         as_context=False,
    #     )
    #     if isinstance(semantic_entries, str):
    #         semantic_entries = []

    #     logger.info(
    #         "Retrieved %d episodic candidates and %d semantic facts",
    #         len(episodic_ranked),
    #         len(semantic_entries),
    #     )

    #     if episodic_ranked:
    #         logger.info(
    #             "Top episodic candidates: %s",
    #             [
    #                 {
    #                     "doc_id": entry.doc_id,
    #                     "granularity": entry.granularity,
    #                     "score": round(score, 4),
    #                 }
    #                 for entry, score in episodic_ranked[:8]
    #             ],
    #         )

    #     if semantic_entries:
    #         logger.info(
    #             "Top semantic facts: %s",
    #             [
    #                 {
    #                     "fact_id": entry.id,
    #                     "triple": entry.triple,
    #                     "support_count": entry.support_count,
    #                     "confidence": round(float(entry.confidence), 4),
    #                 }
    #                 for entry in semantic_entries[:8]
    #             ],
    #         )

    #     episodic_projected = self._project_episodic_candidates_to_30s(episodic_ranked)
    #     semantic_projected, semantic_support_map = self._project_semantic_to_30s(semantic_entries)

    #     candidate_doc_ids = set(episodic_projected.keys())
    #     if not candidate_doc_ids:
    #         logger.warning("No candidate events found from episodic retrieval")
    #         candidate_doc_ids = set()
    #         for entry, _ in episodic_ranked[: self.episodic_top_k]:
    #             for doc_id in self.episodic_memory.expand_entry_to_30s_doc_ids(entry):
    #                 if self.episodic_memory.get_caption_by_doc_id(doc_id, "30sec") is not None:
    #                     candidate_doc_ids.add(doc_id)
    #         if not candidate_doc_ids:
    #             return QAResult(
    #                 question=query,
    #                 answer="Unable to retrieve relevant evidence",
    #                 retrieved_items=[],
    #                 round_history=[],
    #                 num_rounds=1,
    #             )

    #     episodic_norm = self._normalize_dict({doc_id: episodic_projected.get(doc_id, 0.0) for doc_id in candidate_doc_ids})
    #     semantic_norm = self._normalize_dict({doc_id: semantic_projected.get(doc_id, 0.0) for doc_id in candidate_doc_ids})

    #     anchor_scores: Dict[str, float] = {doc_id: episodic_norm.get(doc_id, 0.0) for doc_id in candidate_doc_ids}
    #     ranked_doc_ids = [doc_id for doc_id, _ in sorted(anchor_scores.items(), key=lambda x: -x[1])]

    #     logger.info(
    #         "Top episodic anchor scores before selector: %s",
    #         [
    #             {
    #                 "doc_id": doc_id,
    #                 "anchor": round(anchor_scores.get(doc_id, 0.0), 4),
    #                 "sem": round(semantic_norm.get(doc_id, 0.0), 4),
    #             }
    #             for doc_id in ranked_doc_ids[:8]
    #         ],
    #     )

    #     selector_candidates = self._build_event_selector_candidates(
    #         query=query,
    #         episodic_norm=episodic_norm,
    #         semantic_norm=semantic_norm,
    #         semantic_support_map=semantic_support_map,
    #     )
    #     logger.info(
    #         "Built %d selector candidates: %s",
    #         len(selector_candidates),
    #         [
    #             {
    #                 "index": c["index"],
    #                 "doc_id": c["doc_id"],
    #                 "primary_role": c["primary_role"],
    #                 "ep": c["episodic_score"],
    #                 "tr": c["trigger_score"],
    #                 "ant": c["antecedent_score"],
    #                 "bro": c["broader_score"],
    #             }
    #             for c in selector_candidates
    #         ],
    #     )

    #     selected_doc_ids, selector_reason = self._select_top_events_with_llm(
    #         query=query,
    #         choices=choices,
    #         until_time=until_time,
    #         selector_candidates=selector_candidates,
    #         final_top_k=max(self.episodic_top_k, 1),
    #     )

    #     if not selected_doc_ids:
    #         logger.info("LLM event selector returned no valid doc_ids, fallback to coarse ranking")
    #         top_doc_ids = ranked_doc_ids[: max(self.episodic_top_k, 1)]
    #         selector_reason = (
    #             "Selector fallback: no valid doc_ids were parsed from the selector output. "
    #             "Coarse episodic ranking was used instead."
    #         )
    #     else:
    #         top_doc_ids = []
    #         for doc_id in selected_doc_ids:
    #             if doc_id not in top_doc_ids:
    #                 top_doc_ids.append(doc_id)
    #         if len(top_doc_ids) < max(self.episodic_top_k, 1):
    #             for doc_id in ranked_doc_ids:
    #                 if doc_id not in top_doc_ids:
    #                     top_doc_ids.append(doc_id)
    #                 if len(top_doc_ids) >= max(self.episodic_top_k, 1):
    #                     break

    #     logger.info("Selector reason summary: %s", selector_reason)

    #     logger.info(
    #         "Final selected event anchors: %s",
    #         [
    #             {
    #                 "doc_id": doc_id,
    #                 "anchor": round(anchor_scores.get(doc_id, 0.0), 4),
    #                 "sem": round(semantic_norm.get(doc_id, 0.0), 4),
    #             }
    #             for doc_id in top_doc_ids
    #         ],
    #     )

    #     event_packets = []
    #     for doc_id in top_doc_ids:
    #         packet = self._build_event_packet(
    #             doc_id=doc_id,
    #             score=anchor_scores.get(doc_id, 0.0),
    #             supporting_facts=semantic_support_map.get(doc_id, []),
    #         )
    #         if packet:
    #             event_packets.append(packet)

    #     logger.info("Built %d event packets", len(event_packets))
    #     for doc_id in top_doc_ids:
    #         entry = self.episodic_memory.get_caption_by_doc_id(doc_id, "30sec")
    #         if entry is not None:
    #             logger.info(
    #                 "Event packet anchor %s | time=%s-%s | text=%s",
    #                 doc_id,
    #                 entry.start_time,
    #                 entry.end_time,
    #                 entry.text[:120].replace("\n", " "),
    #             )

    #     semantic_context = self._build_semantic_context(semantic_entries, top_n=min(5, self.semantic_top_k))

    #     retrieved_items: List[RetrievedItem] = []
    #     if event_packets:
    #         retrieved_items.append(
    #             RetrievedItem(
    #                 memory_type="episodic",
    #                 content="\n\n".join(event_packets),
    #                 query=query,
    #                 round_num=1,
    #             )
    #         )
    #     if semantic_context:
    #         retrieved_items.append(
    #             RetrievedItem(
    #                 memory_type="semantic",
    #                 content=semantic_context,
    #                 query=query,
    #                 round_num=1,
    #             )
    #         )

    #     event_images = self.visual_memory.get_event_images(
    #         top_doc_ids,
    #         max_images_per_event=max(self.visual_top_k, 1),
    #     )

    #     if event_images:
    #         num_event_with_images = len(event_images)
    #         num_total_images = sum(len(v) for v in event_images.values())
    #         logger.info(
    #             "Loaded visual evidence for %d events, %d images total",
    #             num_event_with_images,
    #             num_total_images,
    #         )
    #         for doc_id in top_doc_ids:
    #             logger.info("Visual images for %s: %d", doc_id, len(event_images.get(doc_id, [])))

    #         all_images = []
    #         for doc_id in top_doc_ids:
    #             all_images.extend(event_images.get(doc_id, []))

    #         if all_images:
    #             logger.info("Sending %d images to QA", len(all_images))
    #             retrieved_items.append(
    #                 RetrievedItem(
    #                     memory_type="visual",
    #                     content=all_images,
    #                     query=query,
    #                     round_num=1,
    #                 )
    #             )
    #     else:
    #         logger.info("No visual evidence found for final event anchors")

    #     round_history = self._build_round_history(query, top_doc_ids, semantic_entries)

    #     try:
    #         qa_prompt = self.prompt_template_manager.render("qa_egolife")
    #     except Exception as e:
    #         logger.error(f"Failed to load qa_egolife template: {e}")
    #         raise

    #     qa_content = [{"type": "text", "text": full_query + "\n\nContext:\n"}]
    #     qa_content.append({
    #         "type": "text",
    #         "text": (
    #             "Selector summary:\n"
    #             f"Chosen event anchors: {top_doc_ids}\n"
    #             f"Selector reason: {selector_reason}\n"
    #             "The selected event anchors were chosen because they form the strongest evidence chain for this question.\n"
    #             "Use these selected events as the primary basis for answering.\n"
    #             "Do not override a clearly supported conclusion from the selected evidence with a weaker alternative."
    #         )
    #     })
    #     qa_content.extend(self._render_retrieved_items_for_qa(retrieved_items))
    #     if choices:
    #         grounding_lines = []
    #         narrator_labels = []
    #         for k, v in sorted(choices.items()):
    #             v_norm = str(v).strip().lower()
    #             if v_norm in {"me", "myself", "self", "narrator", "the narrator", "speaker"}:
    #                 narrator_labels.append(k)

    #         if narrator_labels:
    #             grounding_lines.append(
    #                 "Important grounding: in this egocentric first-person video, the pronouns 'I', 'me', 'my', and 'myself' refer to the narrator / camera wearer."
    #             )
    #             grounding_lines.append(
    #                 f"If the evidence says the narrator ('I') performed the action, prefer the corresponding choice(s): {', '.join(narrator_labels)}."
    #             )

    #         grounding_lines.append(
    #             "Answer selection rule: choose the option best supported by the retrieved evidence and the selector summary above."
    #         )
    #         grounding_lines.append(
    #             "If the selector reason and selected events clearly support a specific option, do not override it with a weaker alternative."
    #         )
    #         grounding_lines.append(
    #             "Please provide only the final answer from the choices given (e.g., A, B, C, or D)."
    #         )

    #         qa_content.append({"type": "text", "text": "\n" + "\n".join(grounding_lines)})

    #     num_text_blocks = sum(1 for x in qa_content if isinstance(x, dict) and x.get("type") == "text")
    #     num_image_blocks = sum(1 for x in qa_content if isinstance(x, dict) and x.get("type") == "image")
    #     logger.info(
    #         "QA payload prepared: %d text blocks, %d image blocks, %d retrieved items",
    #         num_text_blocks,
    #         num_image_blocks,
    #         len(retrieved_items),
    #     )

    #     qa_messages = copy.deepcopy(qa_prompt)
    #     qa_messages.append({"role": "user", "content": qa_content})

    #     try:
    #         answer = self.respond_llm_model.generate(qa_messages)
    #     except Exception as e:
    #         logger.error(f"Answer generation failed: {e}")
    #         answer = "Unable to generate answer"

    #     return QAResult(
    #         question=query,
    #         answer=answer,
    #         retrieved_items=retrieved_items,
    #         round_history=round_history,
    #         num_rounds=1,
    #     )

    def answer(
        self,
        query: str,
        choices: Optional[Dict[str, str]] = None,
        until_time: Optional[int] = None,
        answer_mode: str = "auto",
        use_image_evidence: bool = True,
        max_image_frames: int = 3,
        stream_handler: Any = None,
        prompt_context: Optional[str] = None,
        generate_answer: bool = True,
        query_constraints: Optional[Dict[str, Any]] = None,
    ) -> QAResult:
        from harnesses.em2mem_online.reasoning.query_constraints import resolve_query_constraints
        query_constraints = resolve_query_constraints(query, query_constraints=query_constraints)
        self.episodic_memory.set_query_constraints(query_constraints)
        if answer_mode not in {"auto", "open_ended", "multiple_choice"}:
            raise ValueError(f"Unsupported answer_mode: {answer_mode}")

        effective_answer_mode = answer_mode
        if effective_answer_mode == "auto":
            effective_answer_mode = "multiple_choice" if choices else "open_ended"
        elif effective_answer_mode == "multiple_choice" and not choices:
            logger.warning("multiple_choice answer_mode requested without choices; falling back to open_ended")
            effective_answer_mode = "open_ended"

        if until_time is not None:
            self.index(until_time)

        query_for_prompt = query
        if prompt_context:
            query_for_prompt = f"{prompt_context.strip()}\n\nUser question:\n{query}"

        full_query = self._build_query_with_time(
            query=query_for_prompt,
            choices=choices,
            until_time=until_time,
        )

        retrieval_start = time.perf_counter()
        episodic_ranked = self.episodic_memory.retrieve_ranked(
            query=query,
            top_k_per_granularity={
                "30sec": max(self.episodic_top_k * 4, 10),
                "3min": max(self.episodic_top_k * 3, 6),
                "10min": max(self.episodic_top_k * 2, 5),
                "1h": max(self.episodic_top_k, 3),
            },
            dedup_by_doc_id=True,
        )
        semantic_entries = self.semantic_memory.retrieve(
            query=query,
            top_k=max(self.semantic_top_k, self.episodic_top_k * 3),
            as_context=False,
        )
        if isinstance(semantic_entries, str):
            semantic_entries = []

        logger.info(
            "Retrieved %d episodic candidates and %d semantic facts",
            len(episodic_ranked),
            len(semantic_entries),
        )

        if episodic_ranked:
            logger.info(
                "Top episodic candidates: %s",
                [
                    {
                        "doc_id": entry.doc_id,
                        "granularity": entry.granularity,
                        "score": round(score, 4),
                    }
                    for entry, score in episodic_ranked[:8]
                ],
            )

        if semantic_entries:
            logger.info(
                "Top semantic facts: %s",
                [
                    {
                        "fact_id": entry.id,
                        "triple": entry.triple,
                        "support_count": entry.support_count,
                        "confidence": round(float(entry.confidence), 4),
                    }
                    for entry in semantic_entries[:8]
                ],
            )

        episodic_projected = self._project_episodic_candidates_to_30s(episodic_ranked, query=query)
        semantic_projected, semantic_support_map = self._project_semantic_to_30s(semantic_entries)

        episodic_projected = {doc_id: score for doc_id, score in episodic_projected.items()
                              if self.episodic_memory._matches_requested_time(self.episodic_memory.get_caption_by_doc_id(doc_id, "30sec"))}
        candidate_doc_ids = set(episodic_projected.keys())
        if not candidate_doc_ids:
            logger.warning("No candidate events found from episodic retrieval")
            candidate_doc_ids = set()
            for entry, _ in episodic_ranked[: self.episodic_top_k]:
                for doc_id in self.episodic_memory.expand_entry_to_30s_doc_ids(entry):
                    if self.episodic_memory.get_caption_by_doc_id(doc_id, "30sec") is not None:
                        candidate_doc_ids.add(doc_id)
            if not candidate_doc_ids:
                return QAResult(
                    question=query,
                    answer="Unable to retrieve relevant evidence",
                    retrieved_items=[],
                    round_history=[],
                    num_rounds=1,
                    answer_mode=effective_answer_mode,
                    timing_ms={
                        "retrieval_ms": int(round((time.perf_counter() - retrieval_start) * 1000)),
                        "selector_ms": 0, "pack_ms": 0, "generation_ms": 0,
                    },
                )

        episodic_norm = self._normalize_dict(
            {doc_id: episodic_projected.get(doc_id, 0.0) for doc_id in candidate_doc_ids}
        )
        semantic_norm = self._normalize_dict(
            {doc_id: semantic_projected.get(doc_id, 0.0) for doc_id in candidate_doc_ids}
        )

        anchor_scores: Dict[str, float] = {
            doc_id: episodic_norm.get(doc_id, 0.0) for doc_id in candidate_doc_ids
        }
        ranked_doc_ids = [doc_id for doc_id, _ in sorted(anchor_scores.items(), key=lambda x: -x[1])]

        logger.info(
            "Top episodic anchor scores before selector: %s",
            [
                {
                    "doc_id": doc_id,
                    "anchor": round(anchor_scores.get(doc_id, 0.0), 4),
                    "sem": round(semantic_norm.get(doc_id, 0.0), 4),
                }
                for doc_id in ranked_doc_ids[:8]
            ],
        )

        selector_candidates = self._build_event_selector_candidates(
            query=query,
            episodic_norm=episodic_norm,
            semantic_norm=semantic_norm,
            semantic_support_map=semantic_support_map,
        )
        logger.info(
            "Built %d selector candidates: %s",
            len(selector_candidates),
            [
                {
                    "index": c["index"],
                    "doc_id": c["doc_id"],
                    "primary_role": c["primary_role"],
                    "ep": c["episodic_score"],
                    "tr": c["trigger_score"],
                    "ant": c["antecedent_score"],
                    "bro": c["broader_score"],
                }
                for c in selector_candidates
            ],
        )

        selector_start = time.perf_counter()
        retrieval_ms = int(round((selector_start - retrieval_start) * 1000))
        selected_doc_ids, selector_reason = self._select_top_events_with_llm(
            query=query,
            choices=choices,
            until_time=until_time,
            selector_candidates=selector_candidates,
            final_top_k=max(self.episodic_top_k, 1),
        )
        selector_ms = int(round((time.perf_counter() - selector_start) * 1000))

        if not selected_doc_ids:
            logger.info("LLM event selector returned no valid doc_ids, fallback to coarse ranking")
            top_doc_ids = ranked_doc_ids[: max(self.episodic_top_k, 1)]
            selector_reason = (
                "Selector fallback: no valid doc_ids were parsed from the selector output. "
                "Coarse episodic ranking was used instead."
            )
        else:
            # A single LLM choice is not proof that all other retrieved events
            # are irrelevant. Keep one bounded alternative from the same pool.
            top_doc_ids = []
            for doc_id in selected_doc_ids:
                if doc_id not in top_doc_ids:
                    top_doc_ids.append(doc_id)

            top_doc_ids = top_doc_ids[: max(self.episodic_top_k, 1)]

            top_doc_ids, alternative = self._retain_retrieval_alternative(
                top_doc_ids, selector_candidates, max(self.episodic_top_k, 1))
            if alternative:
                selector_reason += f" Recall alternative from coarse retrieval: {alternative}; unverified candidate."

            logger.info(
                "Keeping %d event anchors including bounded recall alternative if needed: %s",
                len(top_doc_ids),
                top_doc_ids,
            )

        from harnesses.em2mem_online.reasoning.query_constraints import constraint_windows, reserve_time_coverage
        windows = constraint_windows(query_constraints)
        if len(windows) > 1:
            selected_pool = sorted(selector_candidates, key=lambda item: (item["doc_id"] not in top_doc_ids, -item.get("episodic_score", 0)))
            top_doc_ids = [item["doc_id"] for item in reserve_time_coverage(selected_pool, windows, max(self.episodic_top_k, 1))]
            selector_reason += " Explicit time-window representatives reserved after selection."

        logger.info("Selector reason summary: %s", selector_reason)

        logger.info(
            "Final selected event anchors: %s",
            [
                {
                    "doc_id": doc_id,
                    "anchor": round(anchor_scores.get(doc_id, 0.0), 4),
                    "sem": round(semantic_norm.get(doc_id, 0.0), 4),
                }
                for doc_id in top_doc_ids
            ],
        )

        pack_start = time.perf_counter()
        event_packets = []
        for doc_id in top_doc_ids:
            packet = self._build_event_packet(
                doc_id=doc_id,
                score=anchor_scores.get(doc_id, 0.0),
                supporting_facts=semantic_support_map.get(doc_id, []),
            )
            if packet:
                event_packets.append(packet)

        logger.info("Built %d event packets", len(event_packets))
        for doc_id in top_doc_ids:
            entry = self.episodic_memory.get_caption_by_doc_id(doc_id, "30sec")
            if entry is not None:
                logger.info(
                    "Event packet anchor %s | time=%s-%s | text=%s",
                    doc_id,
                    entry.start_time,
                    entry.end_time,
                    entry.text[:120].replace("\n", " "),
                )

        logger.info(
            "QA evidence packaging | num_selected_events=%d | selector_only=%s | global_semantic_context=%s",
            len(top_doc_ids),
            True,
            False,
        )

        retrieved_items: List[RetrievedItem] = []
        if event_packets:
            retrieved_items.append(
                RetrievedItem(
                    memory_type="episodic",
                    content="\n\n".join(event_packets),
                    query=query,
                    round_num=1,
                )
            )

        event_images: Dict[str, List[Any]] = {}
        if use_image_evidence and generate_answer:
            # ``max_image_frames`` historically doubled as the per-event image
            # limit.  Keep accepting a smaller caller override, but never allow
            # a request-wide value (for example 9) to turn into 9 images for
            # every selected event.  The defaults are aligned with the local
            # Qwen/vLLM request budget: three images per evidence, nine total.
            configured_per_event = max(0, _env_int("EM2MEM_IMAGES_PER_EVIDENCE_LIMIT", 3))
            try:
                requested_per_event = int(max_image_frames)
            except (TypeError, ValueError):
                requested_per_event = configured_per_event
            if requested_per_event > 0:
                image_limit = min(configured_per_event, requested_per_event)
            else:
                image_limit = configured_per_event
            total_image_limit = max(0, _env_int("EM2MEM_QUERY_MAX_TOTAL_IMAGES", 9))
            if image_limit > 0 and total_image_limit > 0:
                event_images = self.visual_memory.get_event_images(
                    top_doc_ids,
                    max_images_per_event=image_limit,
                    total_max_images=total_image_limit,
                )

        if event_images:
            num_event_with_images = len(event_images)
            num_total_images = sum(len(v) for v in event_images.values())
            logger.info(
                "Loaded visual evidence for %d events, %d images total",
                num_event_with_images,
                num_total_images,
            )
            for doc_id in top_doc_ids:
                logger.info("Visual images for %s: %d", doc_id, len(event_images.get(doc_id, [])))

            all_images = []
            for doc_id in top_doc_ids:
                all_images.extend(event_images.get(doc_id, []))

            if all_images:
                logger.info("Sending %d images to QA", len(all_images))
                retrieved_items.append(
                    RetrievedItem(
                        memory_type="visual",
                        content=all_images,
                        query=query,
                        round_num=1,
                    )
                )
        else:
            logger.info("No visual evidence found for final event anchors")

        round_history = self._build_round_history(query, top_doc_ids, semantic_entries)

        pack_ms = int(round((time.perf_counter() - pack_start) * 1000))
        answer = ""
        model_response_text = ""
        error_debug = ""
        fallback_used = False
        llm_debug: Dict[str, Any] = {}
        generation_ms = 0
        qa_template_name = "qa_egolife" if effective_answer_mode == "multiple_choice" else "qa_egolife_open"
        if generate_answer:
            # qa_template_name = "qa_egolife" if effective_answer_mode == "multiple_choice" else "qa_egolife_open"
            try:
                qa_prompt = self.prompt_template_manager.render(qa_template_name)
            except Exception as e:
                logger.error(f"Failed to load {qa_template_name} template: {e}")
                raise

            qa_content = [{"type": "text", "text": full_query + "\n\nSelected evidence:\n"}]
            qa_content.append({
                "type": "text",
                "text": (
                    "Answer from the selected evidence below. Prefer direct support over weaker related context."
                )
            })
            qa_content.extend(self._render_retrieved_items_for_qa(retrieved_items))

            if effective_answer_mode == "multiple_choice" and choices:
                grounding_lines = []
                narrator_labels = []
                for k, v in sorted(choices.items()):
                    v_norm = str(v).strip().lower()
                    if v_norm in {"me", "myself", "self", "narrator", "the narrator", "speaker"}:
                        narrator_labels.append(k)

                if narrator_labels:
                    grounding_lines.append(
                        "Important grounding: in this egocentric first-person video, the pronouns 'I', 'me', 'my', and 'myself' refer to the narrator / camera wearer."
                    )
                    grounding_lines.append(
                        f"If the evidence says the narrator ('I') performed the action, prefer the corresponding choice(s): {', '.join(narrator_labels)}."
                    )

                grounding_lines.append(
                    "Choose the option best supported by the retrieved evidence."
                )
                grounding_lines.append(
                    "Please provide only the final answer from the choices given (e.g., A, B, C, or D)."
                )

                qa_content.append({"type": "text", "text": "\n" + "\n".join(grounding_lines)})

            num_text_blocks = sum(1 for x in qa_content if isinstance(x, dict) and x.get("type") == "text")
            num_image_blocks = sum(1 for x in qa_content if isinstance(x, dict) and x.get("type") == "image")
            logger.info(
                "QA payload prepared: %d text blocks, %d image blocks, %d retrieved items",
                num_text_blocks,
                num_image_blocks,
                len(retrieved_items),
            )

            qa_messages = copy.deepcopy(qa_prompt)
            qa_messages.append({"role": "user", "content": qa_content})
            generation_start = time.perf_counter()
            try:
                answer = self.respond_llm_model.generate(qa_messages)
                model_response_text = "" if answer is None else str(answer).strip()
                llm_debug = dict(getattr(self.respond_llm_model, "last_debug", {}) or {})
            except Exception as e:
                logger.error(f"Answer generation failed: {e}")
                answer = "Unable to generate answer"
                error_debug = f"{type(e).__name__}: {e}"
            generation_ms = int(round((time.perf_counter() - generation_start) * 1000))
        else:
            answer = ""

        semantic_fact_ids: List[str] = []
        seen_fact_ids = set()
        for doc_id in top_doc_ids:
            for fact in semantic_support_map.get(doc_id, []) or []:
                fact_id = str(getattr(fact, "id", "") or "")
                if fact_id and fact_id not in seen_fact_ids:
                    seen_fact_ids.add(fact_id)
                    semantic_fact_ids.append(fact_id)
        if not semantic_fact_ids:
            for fact in semantic_entries[: min(len(semantic_entries), max(self.semantic_top_k, 5))]:
                fact_id = str(getattr(fact, "id", "") or "")
                if fact_id and fact_id not in seen_fact_ids:
                    seen_fact_ids.add(fact_id)
                    semantic_fact_ids.append(fact_id)

        visual_event_image_counts = {doc_id: len(event_images.get(doc_id, [])) for doc_id in top_doc_ids if event_images.get(doc_id, [])}

        return QAResult(
            question=query,
            answer=answer,
            retrieved_items=retrieved_items,
            round_history=round_history,
            num_rounds=1,
            answer_mode=effective_answer_mode,
            qa_template_name=qa_template_name,
            selected_doc_ids=top_doc_ids,
            # A later targeted observation pass may recover a candidate that
            # the selector omitted. Preserve its original projected score,
            # rather than replacing it with an unrelated rule-match score.
            event_scores={doc_id: {"raw_score": float(episodic_projected.get(doc_id, 0.0)),
                                   "score": float(anchor_scores.get(doc_id, 0.0)),
                                   "semantic_score": float(semantic_norm.get(doc_id, 0.0)),
                                   "score_policy": "absolute_projected_score_s_over_1_plus_s",
                                   "score_provenance": "episodic_projection"}
                          for doc_id in candidate_doc_ids},
            selector_reason=selector_reason,
            semantic_fact_ids=semantic_fact_ids,
            visual_event_image_counts=visual_event_image_counts,
            model_response_text=model_response_text,
            error_debug=error_debug,
            fallback_used=fallback_used,
            llm_debug=llm_debug,
            timing_ms={
                "retrieval_ms": retrieval_ms,
                "selector_ms": selector_ms,
                "pack_ms": pack_ms,
                "generation_ms": generation_ms if generate_answer else None,
                "generate_answer": bool(generate_answer),
            },
        )

    # -----------------------------------------------------
    # lifecycle helpers
    # -----------------------------------------------------

    def reset_index(self) -> None:
        self.episodic_memory.reset_index()
        self.semantic_memory.reset_index()
        self.visual_memory.reset_index()
        self.indexed_time = 0
        logger.info("All memory indices reset")

    def cleanup(self) -> None:
        self.semantic_memory.cleanup()
        self.visual_memory.cleanup()
        logger.info("Memory cleanup complete")

    def get_indexed_time(self) -> str:
        return transform_timestamp(str(self.indexed_time))

    def set_retrieval_top_k(
        self,
        episodic: Optional[int] = None,
        semantic: Optional[int] = None,
        visual: Optional[int] = None,
    ) -> None:
        if episodic is not None:
            self.episodic_top_k = episodic
        if semantic is not None:
            self.semantic_top_k = semantic
        if visual is not None:
            self.visual_top_k = visual
