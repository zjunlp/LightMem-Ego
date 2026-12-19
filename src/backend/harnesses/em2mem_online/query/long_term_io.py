"""Snapshot file resolution and result views for the runtime and evaluation CLI."""
from __future__ import annotations

import glob
import os
from typing import Any, Dict, List, Optional, Tuple

OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-5")


def load_json(file_path: str) -> Any:
    from harnesses.em2mem_online.preprocess.io_utils import documents
    return documents.load_document(file_path)


def _first_existing(candidates: List[str]) -> Optional[str]:
    for path in candidates:
        if path and os.path.exists(path):
            return path
    return None


def _glob_first(candidates: List[str]) -> Optional[str]:
    for pattern in candidates:
        matched = sorted(glob.glob(pattern))
        if matched:
            return matched[0]
    return None


def build_episodic_caption_file_map(base_dir: str, subject: str) -> Dict[str, str]:
    file_map: Dict[str, str] = {}
    scale_to_patterns = {
        "30sec": [
            os.path.join(base_dir, f"{subject}_EVIDENCE_30sec.json"),
            os.path.join(base_dir, f"{subject}_30sec.json"),
            os.path.join(base_dir, f"{subject}_EVIDENCE_SMOKE_30sec.json"),
        ],
        "3min": [
            os.path.join(base_dir, f"{subject}_EVIDENCE_3min.json"),
            os.path.join(base_dir, f"{subject}_3min.json"),
            os.path.join(base_dir, f"{subject}_EVIDENCE_SMOKE_3min.json"),
        ],
        "10min": [
            os.path.join(base_dir, f"{subject}_EVIDENCE_10min.json"),
            os.path.join(base_dir, f"{subject}_10min.json"),
            os.path.join(base_dir, f"{subject}_EVIDENCE_SMOKE_10min.json"),
        ],
        "1h": [
            os.path.join(base_dir, f"{subject}_EVIDENCE_1h.json"),
            os.path.join(base_dir, f"{subject}_1h.json"),
            os.path.join(base_dir, f"{subject}_EVIDENCE_SMOKE_1h.json"),
        ],
    }
    scale_to_globs = {
        "30sec": [os.path.join(base_dir, "*30sec.json"), os.path.join(base_dir, "*30s.json")],
        "3min": [os.path.join(base_dir, "*3min.json")],
        "10min": [os.path.join(base_dir, "*10min.json")],
        "1h": [os.path.join(base_dir, "*1h.json")],
    }
    for scale in ["30sec", "3min", "10min", "1h"]:
        path = _first_existing(scale_to_patterns[scale]) or _glob_first(scale_to_globs[scale])
        if path:
            file_map[scale] = path
    return file_map


def build_episodic_sidecar_file_maps(base_dir: str, model_name: str) -> Tuple[Dict[str, str], Dict[str, str]]:
    triplet_files = {}
    graph_files = {}
    folder_candidates = {
        "30sec": ["30s", "30sec"],
        "3min": ["3min"],
        "10min": ["10min"],
        "1h": ["1h"],
    }
    for scale, folders in folder_candidates.items():
        triplet_candidates = []
        graph_candidates = []
        for folder in folders:
            filename_scale = "30s" if scale == "30sec" else scale
            triplet_candidates.append(os.path.join(base_dir, folder, f"episodic_triplets_{filename_scale}_{model_name}.json"))
            graph_candidates.append(os.path.join(base_dir, folder, f"episodic_graph_{filename_scale}_{model_name}.json"))
        triplet_path = _first_existing(triplet_candidates)
        graph_path = _first_existing(graph_candidates)
        if triplet_path:
            triplet_files[scale] = triplet_path
        if graph_path:
            graph_files[scale] = graph_path
    return triplet_files, graph_files


def filter_existing_files(file_map: Dict[str, str]) -> Dict[str, str]:
    return {k: v for k, v in file_map.items() if os.path.exists(v)}


def infer_visual_evidence_file(episodic_caption_root: str, subject: str, user_specified: Optional[str]) -> Optional[str]:
    if user_specified:
        return user_specified if os.path.exists(user_specified) else None

    candidates = [
        os.path.join(episodic_caption_root, f"{subject}_evidence.json"),
        os.path.join(episodic_caption_root, f"{subject}_EVIDENCE_30sec.json"),
        os.path.join(episodic_caption_root, f"{subject}_30sec.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            return path

    globbed = sorted(glob.glob(os.path.join(episodic_caption_root, "*evidence*.json")))
    if globbed:
        return globbed[0]
    return None


def resolve_semantic_path(semantic_root: str, retriever_model: str) -> str:
    semantic_path = _first_existing([
        os.path.join(semantic_root, f"semantic_memory_{retriever_model}.json"),
        os.path.join(semantic_root, f"semantic_memory_{OPENAI_MODEL}.json"),
        os.path.join(semantic_root, f"semantic_consolidation_results_{retriever_model}.json"),
        os.path.join(semantic_root, f"semantic_consolidation_results_{OPENAI_MODEL}.json"),
    ])
    if semantic_path is None:
        candidates = sorted(glob.glob(os.path.join(semantic_root, "semantic_memory_*.json")))
        if candidates:
            semantic_path = candidates[0]
    if semantic_path is None:
        candidates = sorted(glob.glob(os.path.join(semantic_root, "semantic_consolidation_results_*.json")))
        if candidates:
            semantic_path = candidates[0]
    if semantic_path is None or not os.path.exists(semantic_path):
        raise FileNotFoundError(f"Semantic memory file not found under: {semantic_root}")
    return semantic_path


def build_until_timestamp(day: str, time_code: str) -> int:
    from em2mem.memory.timestamp_utils import memory_timestamp_range

    start_ts, _ = memory_timestamp_range(day, time_code, time_code)
    return start_ts


def summarize_selected_events(em2mem_memory: Any, doc_ids: List[str]) -> List[Dict[str, Any]]:
    summaries: List[Dict[str, Any]] = []
    for doc_id in doc_ids:
        entry = em2mem_memory.episodic_memory.get_caption_by_doc_id(doc_id, "30sec")
        visual_entry = em2mem_memory.visual_memory.get_clip_by_doc_id(doc_id)
        if entry is None:
            continue
        summaries.append({
            "doc_id": doc_id,
            "date": getattr(entry, "date", ""),
            "start_time": getattr(entry, "start_time", ""),
            "end_time": getattr(entry, "end_time", ""),
            "text": getattr(entry, "text", ""),
            "visual_summary": getattr(entry, "visual_summary", ""),
            "metadata": dict(getattr(entry, "metadata", {}) or {}),
            "video_path": getattr(visual_entry, "video_path", "") if visual_entry is not None else "",
            "keyframe_paths": list(getattr(visual_entry, "keyframe_paths", []) or []) if visual_entry is not None else [],
            "num_keyframes": len(list(getattr(visual_entry, "keyframe_paths", []) or [])) if visual_entry is not None else 0,
            "scene_summary": dict(getattr(visual_entry, "scene_summary", {}) or {}) if visual_entry is not None else {},
            "keyframe_caption": str(getattr(visual_entry, "keyframe_caption", "") or "") if visual_entry is not None else "",
        })
    return summaries


def summarize_semantic_facts(em2mem_memory: Any, fact_ids: List[str]) -> List[Dict[str, Any]]:
    summaries: List[Dict[str, Any]] = []
    if not fact_ids:
        return summaries
    semantic = em2mem_memory.semantic_memory
    wanted = set(fact_ids)
    matches = {}
    for entry in semantic.indexed_entries:
        if entry.id in wanted:
            matches.setdefault(entry.id, entry)
            if len(matches) == len(wanted):
                break
    for fact_id in fact_ids:
        entry = matches.get(fact_id)
        if entry is None:
            continue
        summaries.append({
            "fact_id": entry.id,
            "triple": list(entry.triple),
            "semantic_summary": getattr(entry, "semantic_summary", ""),
            "confidence": float(getattr(entry, "confidence", 0.0)),
            "support_count": int(getattr(entry, "support_count", 0)),
            "support_event_ids": list(em2mem_memory.semantic_memory.get_support_event_ids(entry, limit=10)),
            "provenance_root_ids": list(getattr(entry, "provenance_root_ids", []) or []),
        })
    return summaries


def summarize_retrieved_items(qa_result) -> List[Dict[str, Any]]:
    summaries: List[Dict[str, Any]] = []
    for item in qa_result.retrieved_items:
        if item.memory_type == "visual":
            content_summary = {"num_images": len(item.content) if isinstance(item.content, list) else 0}
        else:
            text = item.content if isinstance(item.content, str) else ""
            content_summary = {"preview": text[:800]}
        summaries.append({
            "memory_type": item.memory_type,
            "query": item.query,
            "round_num": item.round_num,
            **content_summary,
        })
    return summaries
