from __future__ import annotations

import hashlib
import json
import os
import sys
import threading
import time
import traceback
from collections import deque
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import settings as storage_settings
from config_values import env_bool as _env_bool
from config_values import env_int as _env_int
from harnesses.em2mem_online.model_context import model_name as session_model_name
from harnesses.em2mem_online.model_context import query_model
from harnesses.em2mem_online.model_policy import query_model_for

from .answer_prompts import (
    build_visual_answer_prompt,
    _answer_language_instruction,
    _build_local_evidence_answer,
    _build_short_term_answer,
    _build_short_term_llm_prompt,
)
from .generation import (
    _attach_stream_latency,
    _emit_stream_event,
    _extract_stream_timing,
    _llm_generate_with_retries,
    _llm_stream_with_retries,
    _make_timed_chunk_handler,
)
from . import long_term_evidence
from .long_term_evidence import collect_long_term_evidence, time_anchors
from .event_comparison import comparison_vectors, shortlist
from .memory_completeness import (
    _apply_current_tail_requirement,
    _apply_image_fallback_to_route,
    _attach_memory_completeness,
    _diagnose_partial_memory,
    _mark_partial_fallback,
)
from .query_time import (
    _canonical_segment_id,
    _event_timestamps,
    _hhmmssff_to_seconds,
    _keyframe_timestamp,
    _normalize_frame_timestamps_in_context,
    _normalize_keyframe_timestamp,
    _rokid_query_time_override,
    _safe_float,
    _safe_int,
)
from .question_intent import _is_memory_status_question, _is_visual_event_question, _wants_current_fast_path
from .session_state import (
    _answer_memory_status_question,
    _load_memory_config,
    _mark_active_query_component_versions,
    _memory_version_from_config,
    _session_config_path,
    _session_path,
    _status_not_ready,
)
from .stream_answer import _attach_stream_query_awareness
from .timing import _eval_mark, _finalize_eval_trace, _ms, _new_eval_trace, _qa_timing_ms

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SRC_ROOT = PROJECT_ROOT / "src"
HIPPO_SRC_ROOT = PROJECT_ROOT / "src" / "HippoRAG" / "src"
for _path in (SRC_ROOT, HIPPO_SRC_ROOT):
    if _path.exists() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from harnesses.em2mem_online.memory.current.mcur_query import (
    build_current_prompt,
    build_local_current_answer,
)
from harnesses.em2mem_online.memory.current.mcur_selector import MCurFrameSelector
from harnesses.em2mem_online.memory.current.mcur_store import MCurStore
from harnesses.em2mem_online.memory.short_term.mst_retriever import MSTRetriever
from harnesses.em2mem_online.memory.short_term.mst_store import MSTStore
from harnesses.em2mem_online.preprocess.io_utils import read_json, utc_now_iso, write_json
from harnesses.em2mem_online.query.cache_schema import has_valid_binding, resolved_search_question
from harnesses.em2mem_online.query.coreference_resolver import CoreferenceResolver
from harnesses.em2mem_online.query.day_prompt_context import build_day_context_block
from harnesses.em2mem_online.query.evidence_packer import EvidencePacker, image_evidence_label
from harnesses.em2mem_online.query.evidence_sufficiency import (
    EvidenceSufficiencyEvaluator,
    apply_recent_recall_decision,
)
from harnesses.em2mem_online.query.evidence_validation import validate_evidence
from harnesses.em2mem_online.query.generation_errors import allow_text_fallback, failure_details, mark_answer_failure
from harnesses.em2mem_online.query.interaction_cache import InteractionCache, generation_outcome
from harnesses.em2mem_online.query.memory_fusion import MemoryFusion
from harnesses.em2mem_online.query.memory_plan import RetrievalPlanner
from harnesses.em2mem_online.query.memory_router import MemoryRouter
from harnesses.em2mem_online.query.query_router import QueryRouter
from harnesses.em2mem_online.reasoning.llm_config import (
    answer_openai_client_kwargs,
    external_openai_api_key,
    external_openai_base_url,
)
from harnesses.em2mem_online.reasoning.query_constraints import (
    constraint_window,
    constraint_windows,
    observed_query_time,
    overlaps,
    resolve_query_constraints,
)
from harnesses.em2mem_online.retrieval.evidence_content import (
    content_fields,
)
from harnesses.em2mem_online.retrieval.retrieval_scheme import normalize_long_term_retrieval_scheme
from harnesses.em2mem_online.streaming.pipeline.rokid_day import (
    query_memory_ready,
    resolve_query_long_term_candidates,
    resolve_query_session_context,
)
from harnesses.em2mem_online.visual.visual_index import VisualSearchIndex, load_visual_index
from harnesses.em2mem_online.visual.visual_items import read_visual_items
from harnesses.em2mem_online.visual.visual_schema import normalize_retrieval_mode
from harnesses.em2mem_online.visual.vlm2vec_runtime import get_global_vlm2vec_runtime, l2_normalize


# Preserve the helper used by offline evidence audits.
_merge_supplemental_events = long_term_evidence._merge_supplemental_events


def _query_rag_helpers() -> Any:
    from . import long_term_io

    return long_term_io


def _em2mem_classes(long_term_retrieval_scheme: str | None = None) -> tuple[Any, Any, Any, Any, Any]:
    from em2mem.embedding import EmbeddingModel
    from em2mem.llm import LLMModel, PromptTemplateManager
    from em2mem.memory import EM2Memory, transform_timestamp

    scheme = normalize_long_term_retrieval_scheme(long_term_retrieval_scheme)
    if scheme != "em2memory":
        raise ValueError(f"unsupported long-term retrieval scheme: {scheme}")

    return EmbeddingModel, LLMModel, PromptTemplateManager, EM2Memory, transform_timestamp


def _configure_semantic_embedding_cache(em2mem_memory: Any, semantic_path: str | None, session_dir: Path | None = None) -> None:
    if not semantic_path:
        return
    semantic_memory = getattr(em2mem_memory, "semantic_memory", None)
    if semantic_memory is None or not hasattr(semantic_memory, "embedding_cache_dir"):
        return
    configured_cache_dir = os.getenv("EM2MEM_SEMANTIC_EMBED_CACHE_DIR", "").strip()
    # A new snapshot gets a new directory, but unchanged facts are reusable
    # across snapshots of this session. Never write inside the snapshot.
    parent = session_dir / "em2mem" / "cache" if session_dir else Path(semantic_path).parent
    cache_dir = Path(configured_cache_dir) if configured_cache_dir else parent / ".semantic_embedding_cache"
    try:
        semantic_memory.embedding_cache_dir = cache_dir
        status = getattr(semantic_memory, "embedding_cache_status", None)
        if isinstance(status, dict):
            status.setdefault("enabled", getattr(semantic_memory, "embedding_cache_enabled", True))
            status["dir"] = str(cache_dir)
    except Exception:
        return


def _image_path_runtime_scoped(path: Any) -> bool:
    text = str(path or "").replace("\\", "/").lstrip("/")
    if not text:
        return False
    if text.startswith("stream/day_assets/"):
        return False
    return text.startswith(
        (
            "current/",
            "stream/",
            "short_term/",
            "mcur/",
            "frame_stream/",
            "audio_stream/",
        )
    )


def _effective_total_image_limit(requested: Any) -> int:
    configured = max(0, _env_int("EM2MEM_QUERY_MAX_TOTAL_IMAGES", 9))
    try:
        requested_value = max(0, int(requested or 0))
    except (TypeError, ValueError):
        requested_value = 0
    return min(requested_value, configured)


_SHORT_TERM_ANSWER_MODELS: dict[tuple[Any, ...], Any] = {}


def _interaction_cache_policy(enabled: bool, mode: str) -> tuple[str, bool, bool, bool]:
    mode = str(mode or "auto").strip().lower()
    if mode not in {"auto", "off", "read_only", "write_only"}:
        mode = "auto"
    active = bool(enabled) and _env_bool("EM2MEM_INTERACTION_CACHE_ENABLED", True) and mode != "off"
    return mode, active, active and mode in {"auto", "read_only"}, active and mode in {"auto", "write_only"}


def _finalize_cache_result(
    result: dict[str, Any], *, question: str, resolved_question: str,
    cache_mode: str, interaction_enabled: bool, cache_write_enabled: bool,
    cache_context: dict[str, Any], interaction_cache: InteractionCache | None,
) -> dict[str, Any]:
    """Use the same success/mode contract for loaded, fallback and direct paths."""
    result["generation_status"] = generation_outcome(result)
    update = {"updated": False, "reason": "interaction cache disabled" if not interaction_enabled else "cache_mode does not allow writes"}
    if cache_write_enabled and result.get("status") == "ok" and interaction_cache is not None:
        try:
            update = interaction_cache.update_from_query_result(question, resolved_question, result)
        except Exception as exc:
            update = {"updated": False, "error": str(exc)}
    result.update(cache_used=bool(interaction_enabled), cache_hit=bool(cache_context.get("cache_hit") and cache_context.get("is_followup")),
                  cache_mode=cache_mode, resolved_question=resolved_question,
                  cache_context=_normalize_frame_timestamps_in_context(cache_context), cache_update=update)
    result.setdefault("raw", {}).update(cache_context=result["cache_context"], cache_update=update)
    return result


def _is_current_memory_ready(store: MCurStore, state: dict[str, Any]) -> bool:
    if not isinstance(state, dict):
        return False
    text_ready = bool(
        state.get("current_text_ready")
        or state.get("audio_current_ready")
        or int(state.get("transcript_segment_count", 0) or 0) > 0
        or store.transcript_path.exists()
    )
    return bool(state.get("mcur_ready") and (store.frames_path.exists() or text_ready))


def _frame_open_event_synthetic_evidence(session_dir: Path) -> dict[str, Any] | None:
    state = read_json(session_dir / "stream" / "frame_event_state.json", default={})
    if not isinstance(state, dict):
        return None
    open_event = state.get("open_event") if isinstance(state.get("open_event"), dict) else None
    if not open_event:
        return None
    start = _safe_float(open_event.get("start_time"), 0.0)
    end = _safe_float(open_event.get("last_update_time"), start)
    keyframes = [dict(item) for item in open_event.get("keyframes", []) or [] if isinstance(item, dict)]
    if not keyframes:
        latest = open_event.get("latest_frame") if isinstance(open_event.get("latest_frame"), dict) else {}
        if latest:
            keyframes = [dict(latest)]
    frame_indices = list(open_event.get("source_frame_indices") or [])
    retrieval_text = (
        f"Open frame-stream event from {start:.1f}s to {end:.1f}s with "
        f"{len(frame_indices) or len(keyframes)} uploaded frames; event has not been closed/refined yet."
    )
    return {
        "event_id": open_event.get("open_event_id") or f"synthetic_frame_open_{int(round(start * 1000)):09d}_{int(round(end * 1000)):09d}",
        "input_source": "frame_stream",
        "source": {"type": "frame_audio_stream", "input_source": "frame_stream"},
        "status": "open_provisional",
        "caption_source": "placeholder",
        "event_caption_placeholder": retrieval_text,
        "retrieval_text": retrieval_text,
        "start_time": start,
        "end_time": end,
        "duration": round(max(0.0, end - start), 3),
        "keyframes": keyframes,
        "evidence_frames": list(keyframes),
        "source_frame_indices": frame_indices,
        "diff_stats": dict(open_event.get("diff_stats") or {}),
        "transcript": open_event.get("transcript", ""),
        "transcript_segments": list(open_event.get("transcript_segments") or []),
        "needs_refine": True,
        "synthetic": True,
    }


def _has_current_evidence(session_dir: Path) -> bool:
    try:
        store = MCurStore(session_dir)
        state = store.get_state()
        return _is_current_memory_ready(store, state)
    except Exception:
        return False


def _has_any_query_evidence(session_dir: Path) -> bool:
    if _has_current_evidence(session_dir):
        return True
    if _frame_open_event_synthetic_evidence(session_dir):
        return True
    try:
        store = MSTStore(session_dir)
        if store.is_ready():
            return True
        if store.events_path.exists() and store.events_path.stat().st_size > 0:
            return True
    except Exception:
        pass
    memory_config = read_json(session_dir / "em2mem" / "memory_config.json", default={})
    if isinstance(memory_config, dict):
        readiness = memory_config.get("readiness") if isinstance(memory_config.get("readiness"), dict) else {}
        return bool(
            memory_config.get("latest_fast_ready_version")
            or memory_config.get("latest_ready_memory_version")
            or readiness.get("long_term_partial_ready")
            or readiness.get("long_term_full_ready")
        )
    return False


class LoadedQueryEngine:
    def __init__(
        self,
        session_id: str,
        session_dir: Path,
        memory_config_path: Path,
        memory_config: dict[str, Any],
        em2mem_memory: Any,
        query_args: dict[str, Any],
        visual_evidence_data: list[dict[str, Any]],
        semantic_path: str,
        visual_ready: bool = False,
        visual_items: dict[str, dict[str, Any]] | None = None,
        visual_id_mapping: dict[str, Any] | None = None,
        visual_index: VisualSearchIndex | None = None,
        visual_embedding_model: str | None = None,
        visual_version: int = 0,
        strict_load_only: bool = True,
        latest_ready_memory_version: int | None = None,
        building_memory_version: int | None = None,
        active_query_memory_version: int | None = None,
        preload_status: str = "loaded",
        long_term_retrieval_scheme: str | None = None,
    ) -> None:
        now = time.time()
        self.session_id = session_id
        self.session_dir = session_dir
        self.memory_config_path = memory_config_path
        self.memory_config_mtime = memory_config_path.stat().st_mtime if memory_config_path.exists() else 0.0
        self.memory_config = memory_config
        self.em2mem_memory = em2mem_memory
        self.query_args = query_args
        self.visual_evidence_data = visual_evidence_data
        self.semantic_path = semantic_path
        self.visual_ready = visual_ready
        self.visual_items = visual_items or {}
        self.visual_id_mapping = visual_id_mapping or {}
        self.visual_index = visual_index
        self.visual_embedding_model = visual_embedding_model or ""
        self.visual_loaded_at = now if visual_ready else 0.0
        self.visual_version = visual_version
        self.strict_load_only = strict_load_only
        self.latest_ready_memory_version = latest_ready_memory_version
        self.building_memory_version = building_memory_version
        self.active_query_memory_version = active_query_memory_version or latest_ready_memory_version
        self.preload_status = preload_status
        self.long_term_retrieval_scheme = normalize_long_term_retrieval_scheme(long_term_retrieval_scheme)
        self.loaded_at = now
        self.last_accessed_at = now
        self.query_count = 0
        self._runtime_query_lock = threading.RLock()
        self.recent_queries: deque[dict[str, Any]] = deque(maxlen=20)
        self.interaction_cache = InteractionCache(session_id=session_id, session_dir=session_dir)
        self.mst_store = MSTStore(session_dir)
        self.mst_retriever = MSTRetriever(self.mst_store, embedding_model=getattr(self.em2mem_memory, "embedding_model", None))
        mst_state = self.mst_store.get_state()
        self.short_term_ready = bool(mst_state.get("short_term_ready") and self.mst_store.events_path.exists())
        self.mst_version = int(mst_state.get("mst_version", 0) or 0)
        self.mst_loaded_at = now if self.short_term_ready else 0.0
        self.mcur_store = MCurStore(session_dir)
        mcur_state = self.mcur_store.get_state()
        self.current_ready = _is_current_memory_ready(self.mcur_store, mcur_state)
        self.current_stale = self.mcur_store.is_stale(mcur_state)
        self.mcur_version = int(mcur_state.get("mcur_version", 0) or 0)
        self.mcur_loaded_at = now if self.current_ready else 0.0
        self.frame_index = None
        self.evidence_by_doc_id: dict[str, dict[str, Any]] = {}
        for item in visual_evidence_data:
            if not isinstance(item, dict):
                continue
            for key in ("doc_id", "evidence_doc_id", "segment_id"):
                value = item.get(key)
                if value:
                    self.evidence_by_doc_id[str(value)] = item
                    canonical = _canonical_segment_id(value)
                    if canonical:
                        self.evidence_by_doc_id.setdefault(canonical, item)

    @contextmanager
    def runtime_session_context(
        self, **kwargs: Any,
    ):
        # The bound stores/cache are mutable engine attributes. Concurrent
        # requests sharing an engine must not borrow another request's context.
        with self._runtime_query_lock:
            with self._runtime_session_context_unlocked(**kwargs):
                yield self

    @contextmanager
    def _runtime_session_context_unlocked(
        self,
        *,
        realtime_session_id: str | None = None,
        short_term_session_id: str | None = None,
        interaction_cache_session_id: str | None = None,
        requested_session_id: str | None = None,
        day_context: dict[str, Any] | None = None,
    ):
        original = {
            "runtime_session_id": getattr(self, "runtime_session_id", self.session_id),
            "runtime_session_dir": getattr(self, "runtime_session_dir", self.session_dir),
            "interaction_cache": self.interaction_cache,
            "mst_store": self.mst_store,
            "mst_retriever": self.mst_retriever,
            "short_term_ready": self.short_term_ready,
            "mst_version": self.mst_version,
            "mst_loaded_at": self.mst_loaded_at,
            "mcur_store": self.mcur_store,
            "current_ready": self.current_ready,
            "current_stale": self.current_stale,
            "mcur_version": self.mcur_version,
            "mcur_loaded_at": self.mcur_loaded_at,
            "requested_session_id": getattr(self, "requested_session_id", self.session_id),
            "day_context": getattr(self, "day_context", None),
            "query_time_override": getattr(self, "query_time_override", None),
        }
        realtime_id = str(realtime_session_id or self.session_id)
        short_term_id = str(short_term_session_id or realtime_id)
        cache_id = str(interaction_cache_session_id or realtime_id)
        runtime_dir = self.session_dir.parent / realtime_id
        short_term_dir = self.session_dir.parent / short_term_id
        cache_dir = self.session_dir.parent / cache_id
        try:
            self.runtime_session_id = realtime_id
            self.runtime_session_dir = runtime_dir
            self.requested_session_id = str(requested_session_id or realtime_id)
            self.day_context = dict(day_context or {})
            self.query_time_override = _rokid_query_time_override(self.day_context, runtime_dir)
            self.interaction_cache = InteractionCache(session_id=cache_id, session_dir=cache_dir)
            self.mst_store = MSTStore(short_term_dir)
            self.mst_retriever = MSTRetriever(self.mst_store, embedding_model=getattr(self.em2mem_memory, "embedding_model", None))
            mst_state = self.mst_store.get_state()
            self.short_term_ready = bool(mst_state.get("short_term_ready") and self.mst_store.events_path.exists())
            self.mst_version = int(mst_state.get("mst_version", 0) or 0)
            self.mst_loaded_at = time.time() if self.short_term_ready else 0.0
            self.mcur_store = MCurStore(runtime_dir)
            mcur_state = self.mcur_store.get_state()
            self.current_ready = _is_current_memory_ready(self.mcur_store, mcur_state)
            self.current_stale = self.mcur_store.is_stale(mcur_state)
            self.mcur_version = int(mcur_state.get("mcur_version", 0) or 0)
            self.mcur_loaded_at = time.time() if self.current_ready else 0.0
            yield self
        finally:
            self.runtime_session_id = original["runtime_session_id"]
            self.runtime_session_dir = original["runtime_session_dir"]
            self.interaction_cache = original["interaction_cache"]
            self.mst_store = original["mst_store"]
            self.mst_retriever = original["mst_retriever"]
            self.short_term_ready = original["short_term_ready"]
            self.mst_version = original["mst_version"]
            self.mst_loaded_at = original["mst_loaded_at"]
            self.mcur_store = original["mcur_store"]
            self.current_ready = original["current_ready"]
            self.current_stale = original["current_stale"]
            self.mcur_version = original["mcur_version"]
            self.mcur_loaded_at = original["mcur_loaded_at"]
            self.requested_session_id = original["requested_session_id"]
            self.day_context = original["day_context"]
            self.query_time_override = original["query_time_override"]

    def touch(self) -> None:
        self.last_accessed_at = time.time()

    def close(self) -> None:
        try:
            self.em2mem_memory.cleanup()
        except Exception:
            pass
        finally:
            close = getattr(getattr(self.em2mem_memory, "embedding_model", None), "close", None)
            if callable(close):
                close()

    def _memory_component_versions(self) -> dict[str, Any]:
        config = self.memory_config if isinstance(self.memory_config, dict) else {}
        lag = config.get("lag") if isinstance(config.get("lag"), dict) else {}
        return {
            "fast": config.get("latest_fast_ready_version") or config.get("latest_ready_memory_version") or self.latest_ready_memory_version,
            "visual": config.get("latest_visual_ready_version") or config.get("visual_version") or self.visual_version,
            "graph": config.get("latest_graph_ready_version") or config.get("graph_version"),
            "semantic": config.get("latest_semantic_ready_version") or config.get("semantic_version"),
            "semantic_lagging": bool(lag.get("semantic_lagging")),
            "graph_lagging": bool(lag.get("graph_lagging")),
            "visual_lagging": bool(lag.get("visual_lagging")),
            "readiness": config.get("readiness") if isinstance(config.get("readiness"), dict) else {},
            "em2mem_update_mode": config.get("em2mem_update_mode"),
            "latest_snapshot_version": config.get("latest_snapshot_version"),
            "latest_snapshot_path": config.get("latest_snapshot_path"),
        }

    def needs_reload(self) -> bool:
        try:
            self.memory_config_path.stat()
        except FileNotFoundError:
            return True
        # Loading V3 can outlive publication of V4: mtime alone cannot describe
        # the version of the objects actually installed in this engine.
        config = read_json(self.memory_config_path, default={})
        if not isinstance(config, dict):
            return True
        if config.get("latest_snapshot_path"):
            from harnesses.em2mem_online.memory.incremental.snapshot_manager import pin_query_snapshot
            try:
                config = pin_query_snapshot(self.session_dir, config)
            except (OSError, ValueError, RuntimeError):
                return True
        installed_config = getattr(self, "memory_config", {}) or {}
        if config.get("latest_snapshot_path") != installed_config.get("latest_snapshot_path"):
            return True
        if config.get("visual_checkpoint_path") != installed_config.get("visual_checkpoint_path"):
            return True
        latest_ready = _memory_version_from_config(config)
        if latest_ready and self.active_query_memory_version:
            if int(latest_ready) > int(self.active_query_memory_version):
                return True
        if latest_ready and not self.active_query_memory_version:
            return True
        old_components = self._memory_component_versions()
        component_pairs = (
            ("latest_fast_ready_version", "fast"),
            ("latest_visual_ready_version", "visual"),
            ("latest_graph_ready_version", "graph"),
            ("latest_semantic_ready_version", "semantic"),
        )
        for config_key, component_key in component_pairs:
            new_value = _safe_int(config.get(config_key), 0)
            old_value = _safe_int(old_components.get(component_key), 0)
            if new_value and new_value > old_value:
                return True
        return False

    def _refresh_short_term(self) -> dict[str, Any]:
        state = self.mst_store.get_state()
        ready = bool(state.get("short_term_ready") and self.mst_store.events_path.exists())
        version = int(state.get("mst_version", 0) or 0)
        if ready != self.short_term_ready or version != self.mst_version:
            self.short_term_ready = ready
            self.mst_version = version
            self.mst_retriever.refresh_if_needed()
            self.mst_loaded_at = time.time() if ready else 0.0
        return state

    def _refresh_current(self) -> dict[str, Any]:
        state = self.mcur_store.get_state()
        ready = _is_current_memory_ready(self.mcur_store, state)
        stale = self.mcur_store.is_stale(state)
        version = int(state.get("mcur_version", 0) or 0)
        if ready != self.current_ready or stale != self.current_stale or version != self.mcur_version:
            self.current_ready = ready
            self.current_stale = stale
            self.mcur_version = version
            self.mcur_loaded_at = time.time() if ready else 0.0
        return state

    def _retrieve_short_term(
        self,
        question: str,
        route_decision: dict[str, Any],
        cache_context: dict[str, Any],
    ) -> list[dict[str, Any]]:
        self._refresh_short_term()
        if not self.short_term_ready:
            return []
        memory_route = route_decision.get("memory_route", {}) or {}
        if not memory_route.get("use_short_term"):
            return []
        top_k = int((route_decision.get("short_term_policy") or {}).get("top_k") or route_decision.get("text_top_k") or 5)
        tail = route_decision.get("short_term_tail_range")
        explicit = "use_short_term set by user_override" in route_decision.get("warnings", [])
        if tail and not explicit:
            events = self.mst_store.load_events()
            window = constraint_window(route_decision.get("query_constraints"))
            return [dict(event, score=0.8, source="M_st", score_policy="unaggregated_summary_tail") for event in events if _safe_float(event.get("end_time")) > float(tail[0]) and overlaps(event.get("start_time"), event.get("end_time"), window)][-top_k:]
        return self.mst_retriever.search(question, top_k=top_k, cache_context=cache_context)

    def _runtime_state(self, mst_state: dict[str, Any], mcur_state: dict[str, Any], interaction_enabled: bool) -> dict[str, Any]:
        mst_span = mst_state.get("active_time_span") or mst_state.get("archive_time_span")
        if not mst_span and mst_state.get("last_processed_time") is not None:
            mst_span = [0.0, mst_state.get("last_processed_time")]
        mlt_span = self.memory_config.get("time_span") or self.memory_config.get("video_time_span")
        if not mlt_span:
            entries = getattr(getattr(self.em2mem_memory, "episodic_memory", None), "captions", {}).get("30sec", []) or []
            from harnesses.em2mem_online.memory.time import event_time_seconds
            ends = [event_time_seconds(entry.end_time) for entry in entries]
            ends = [value for value in ends if value is not None]
            if ends:
                mlt_span = [0.0, max(ends)]
        return {
            "current_ready": self.current_ready,
            "current_stale": self.current_stale,
            "short_term_ready": self.short_term_ready,
            "long_term_ready": True,
            "visual_embedding_ready": self.visual_ready,
            "visual_ready": self.visual_ready,
            "cache_ready": bool(interaction_enabled),
            "mcur_time_span": [mcur_state.get("window_start_time"), mcur_state.get("window_end_time")] if mcur_state else None,
            "mst_time_span": mst_span,
            "mlt_time_span": mlt_span,
            "session_id": getattr(self, "requested_session_id", self.session_id),
        }

    def _route_and_plan(
        self,
        question: str,
        request_options: dict[str, Any],
        runtime_state: dict[str, Any],
        cache_context: dict[str, Any],
        query_constraints: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], dict[str, Any], int, int]:
        constraints = resolve_query_constraints(question, query_constraints=query_constraints, latest=observed_query_time(runtime_state))
        memory_router_start = time.perf_counter()
        memory_decision = MemoryRouter().route(
            question=question,
            request_options=request_options,
            runtime_state=runtime_state,
            cache_context=cache_context,
            query_constraints=constraints,
        )
        cache_context["query_constraints"] = memory_decision.get("query_constraints") or {}
        memory_router_ms = _ms(memory_router_start)
        planner_start = time.perf_counter()
        retrieval_plan = RetrievalPlanner().plan(
            memory_decision=memory_decision,
            request_options=request_options,
            runtime_state=runtime_state,
            cache_context=cache_context,
        )
        planner_ms = _ms(planner_start)
        route_decision = QueryRouter().route(
            question,
            request_options={**request_options, "retrieval_mode": retrieval_plan.get("retrieval_mode", request_options.get("retrieval_mode"))},
            session_context={
                "visual_ready": runtime_state.get("visual_embedding_ready"),
                "short_term_ready": runtime_state.get("short_term_ready"),
                "current_ready": runtime_state.get("current_ready"),
                "current_stale": runtime_state.get("current_stale"),
                "long_term_ready": runtime_state.get("long_term_ready"),
                "session_id": getattr(self, "requested_session_id", self.session_id),
            },
            cache_context=cache_context,
            query_constraints=constraints,
        )
        route_decision["query_type"] = memory_decision.get("query_type")
        route_decision["memory_route"] = memory_decision.get("memory_route", {})
        route_decision["fallback_order"] = memory_decision.get("fallback_order", [])
        route_decision["memory_priority"] = memory_decision.get("memory_priority", {})
        route_decision["memory_router_reason"] = memory_decision.get("reason", "")
        route_decision["retrieval_plan"] = retrieval_plan.get("retrieval_plan", {})
        plan_map = retrieval_plan.get("retrieval_plan", {}) or {}
        route_decision["short_term_policy"] = {
            "enabled": bool((plan_map.get("M_st") or {}).get("enabled")),
            "ready": bool(runtime_state.get("short_term_ready")),
            "reason": memory_decision.get("reason", ""),
            "top_k": int((plan_map.get("M_st") or {}).get("top_k") or request_options.get("top_k") or 5),
        }
        route_decision["current_policy"] = {
            "enabled": bool((plan_map.get("M_cur") or {}).get("enabled")),
            "ready": bool(runtime_state.get("current_ready")),
            "stale": bool(runtime_state.get("current_stale")),
            "reason": memory_decision.get("reason", ""),
            "top_k": 1,
        }
        route_decision["retrieval_mode"] = retrieval_plan.get("retrieval_mode") or route_decision.get("retrieval_mode")
        route_decision["retrieval_mode_source"] = retrieval_plan.get("retrieval_mode_source") or route_decision.get("retrieval_mode_source")
        route_decision["use_image_evidence"] = bool(retrieval_plan.get("use_image_evidence"))
        route_decision["use_image_evidence_source"] = retrieval_plan.get("use_image_evidence_source") or route_decision.get("use_image_evidence_source")
        route_decision["max_image_evidence"] = int(retrieval_plan.get("max_image_evidence") or 0)
        route_decision["candidate_budgets"] = retrieval_plan.get("candidate_budgets", {})
        route_decision["text_top_k"] = int(retrieval_plan.get("text_top_k") or route_decision.get("text_top_k") or request_options.get("text_top_k") or request_options.get("top_k") or 5)
        route_decision["visual_top_k"] = int(retrieval_plan.get("visual_top_k") or route_decision.get("visual_top_k") or request_options.get("visual_top_k") or 8)
        route_decision["final_evidence_k"] = int(retrieval_plan.get("final_evidence_k") or route_decision.get("final_evidence_k") or 4)
        route_decision["evidence_frames_k"] = int(retrieval_plan.get("evidence_frames_k") or route_decision.get("evidence_frames_k") or 5)
        route_decision["memory_router_decision"] = memory_decision
        route_decision["query_constraints"] = memory_decision.get("query_constraints") or {}
        route_decision["short_term_tail_range"] = memory_decision.get("short_term_tail_range")
        route_decision.setdefault("warnings", [])
        for warning in memory_decision.get("warnings", []) + retrieval_plan.get("warnings", []):
            if warning not in route_decision["warnings"]:
                route_decision["warnings"].append(warning)
        return route_decision, retrieval_plan, memory_router_ms, planner_ms

    def _retrieve_current_results(
        self,
        question: str,
        route_decision: dict[str, Any],
        retrieval_plan: dict[str, Any],
    ) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
        plan = (retrieval_plan.get("retrieval_plan") or {}).get("M_cur") or {}
        if not plan.get("enabled"):
            return [], {}, {}
        current_context = self.mcur_store.get_current_context()
        window = constraint_window(route_decision.get("query_constraints"))
        if window:
            current_context["frames"] = [frame for frame in current_context.get("frames", []) if overlaps(frame.get("timestamp"), frame.get("timestamp"), window)]
        if not current_context.get("mcur_ready") or current_context.get("is_stale"):
            return [], current_context, {}
        selection = MCurFrameSelector().select_frames_for_query(
            current_context,
            question,
            max_images=plan.get("max_images") or route_decision.get("max_image_evidence") or 0,
            max_frames=plan.get("max_evidence_frames") or route_decision.get("evidence_frames_k") or 5,
        )
        return [{"current_context": current_context, "current_selection": selection}], current_context, selection

    def _fuse_memory_results(
        self,
        memory_results: dict[str, Any],
        route_decision: dict[str, Any],
        retrieval_plan: dict[str, Any],
        cache_context: dict[str, Any],
    ) -> dict[str, Any]:
        memory_decision = route_decision.get("memory_router_decision") or {
            "memory_route": route_decision.get("memory_route", {}),
            "memory_priority": route_decision.get("memory_priority", {}),
        }
        return MemoryFusion().fuse(
            memory_results=memory_results,
            memory_decision=memory_decision,
            retrieval_plan=retrieval_plan,
            query_type=str(route_decision.get("query_type") or "general_qa"),
            cache_context=cache_context,
        )

    def query(
        self,
        question: str,
        top_k: int = 5,
        latency: dict[str, Any] | None = None,
        use_image_evidence: Any = "auto",
        max_image_frames: int = 3,
        retrieval_mode: str = "auto",
        max_image_evidence: int | None = None,
        text_top_k: int | None = None,
        visual_top_k: int = 8,
        final_evidence_k: int | None = None,
        use_interaction_cache: bool = True,
        cache_mode: str = "auto",
        memory_mode: str = "auto",
        use_current: bool | None = None,
        use_short_term: bool | None = None,
        use_long_term: bool | None = None,
        debug_router: bool = False,
        stream_handler: Any = None,
        eval_trace: dict[str, Any] | None = None,
        query_constraints: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        _eval_mark(eval_trace, "retrieval_started_at")
        explicit_long_term_request = bool(
            use_long_term is not None
            or str(retrieval_mode or "auto").strip().lower() in {"text_only", "visual_only", "hybrid"}
        )
        cache_mode, interaction_enabled, cache_read_enabled, cache_write_enabled = _interaction_cache_policy(use_interaction_cache, cache_mode)
        # Resolve relative cache windows against this stream's observed frontier.
        mst_state = self._refresh_short_term()
        mcur_state = self._refresh_current()
        runtime_state = self._runtime_state(mst_state, mcur_state, interaction_enabled)
        constraints = resolve_query_constraints(question, query_constraints=query_constraints, latest=observed_query_time(runtime_state))
        cache_context: dict[str, Any] = {
            "cache_hit": False,
            "is_followup": False,
            "confidence": 0.0,
            "reason": "interaction cache disabled" if not interaction_enabled else "no cache context",
        }
        resolved_question = question
        if cache_read_enabled:
            try:
                cache_context = CoreferenceResolver().resolve(
                    question, self.interaction_cache, latest_seconds=observed_query_time(runtime_state), query_constraints=constraints
                )
                resolved_question = resolved_search_question(question, cache_context)
            except Exception as exc:
                cache_context = {
                    "cache_hit": False,
                    "is_followup": False,
                    "confidence": 0.0,
                    "reason": f"cache resolver failed: {exc}",
                    "warnings": [str(exc)],
                }
        cache_context = _normalize_frame_timestamps_in_context(cache_context)
        cache_context["query_constraints"] = constraints
        request_options = {
            "memory_mode": memory_mode,
            "retrieval_mode": retrieval_mode,
            "use_image_evidence": use_image_evidence,
            "max_image_evidence": max_image_evidence,
            "top_k": top_k,
            "text_top_k": text_top_k,
            "visual_top_k": visual_top_k,
            "final_evidence_k": final_evidence_k,
            "use_current": use_current,
            "use_short_term": use_short_term,
            "use_long_term": use_long_term,
            "use_interaction_cache": interaction_enabled,
            "debug_router": debug_router,
        }
        route_decision, retrieval_plan, memory_router_ms, retrieval_planner_ms = self._route_and_plan(
            question=question,
            request_options=request_options,
            runtime_state=runtime_state,
            cache_context=cache_context,
            query_constraints=constraints,
        )
        router_ms = memory_router_ms + retrieval_planner_ms
        retrieval_mode = normalize_retrieval_mode(route_decision["retrieval_mode"])
        use_image_evidence = bool(route_decision["use_image_evidence"])
        max_image_evidence = int(route_decision.get("max_image_evidence") or 0)
        text_top_k = int(route_decision.get("text_top_k") or top_k)
        visual_top_k = int(route_decision.get("visual_top_k") or visual_top_k)
        final_evidence_k = int(route_decision.get("final_evidence_k") or final_evidence_k)
        memory_route = route_decision.get("memory_route") or {}
        if not any(memory_route.get(key) for key in ("use_current", "use_short_term", "use_long_term")):
            return {"status": "not_ready", "session_id": self.session_id, "question": question,
                    "message": "No enabled memory source is available for this query.",
                    "route_decision": route_decision, "memory_route": memory_route, "evidence_frames": []}
        current_results, current_context, current_selection = self._retrieve_current_results(
            resolved_question,
            route_decision,
            retrieval_plan,
        )
        current_partial_diag = _diagnose_partial_memory(
            question=question,
            route_decision=route_decision,
            current_results=current_results,
            short_term_results=[],
            memory_config=self.memory_config,
            visual_ready=self.visual_ready,
            long_term_ready=bool(self.latest_ready_memory_version),
        )
        _apply_image_fallback_to_route(route_decision, current_partial_diag)
        use_image_evidence = bool(route_decision["use_image_evidence"])
        max_image_evidence = int(route_decision.get("max_image_evidence") or 0)
        current_only = bool(memory_route.get("use_current")) and not memory_route.get("use_short_term") and not memory_route.get("use_long_term")
        if current_only and (retrieval_mode == "current" or (route_decision.get("memory_route") or {}).get("use_current")):
            if self.current_ready and not self.current_stale:
                result = _answer_current_memory(
                    session_id=getattr(self, "requested_session_id", self.session_id),
                    session_dir=getattr(self, "runtime_session_dir", self.session_dir),
                    question=question,
                    resolved_question=resolved_question,
                    route_decision=route_decision,
                    cache_context=cache_context,
                    latency=dict(latency or {}),
                    router_ms=router_ms,
                    long_term_ready=True,
                    short_term_ready=self.short_term_ready,
                    cache_used=interaction_enabled,
                    cache_hit=bool(cache_context.get("cache_hit") and cache_context.get("is_followup")),
                    cache_mode=cache_mode,
                    day_context=getattr(self, "day_context", None),
                    stream_handler=stream_handler,
                )
                result["visual_embedding_ready"] = self.visual_ready
                result["pipeline_mode"] = self.memory_config.get("pipeline_mode", os.getenv("EM2MEM_PIPELINE_MODE", "mst"))
                result["active_30s_source"] = self.memory_config.get("active_30s_source") or self.memory_config.get("em2mem_30s_input_source")
                result["episodic_source"] = self.memory_config.get("episodic_source")
                result["legacy_evidence_used"] = bool(self.memory_config.get("legacy_evidence_used") or self.memory_config.get("legacy_evidence_fallback_used"))
                result["retrieval_plan"] = retrieval_plan.get("retrieval_plan", {})
                result["memory_results"] = {
                    "current_results": current_results,
                    "short_term_results": [],
                    "long_term_results": [],
                    "cache_context": cache_context,
                }
                result["fusion_summary"] = {
                    "input_counts": {"M_cur": len(current_results), "M_st": 0, "M_lt": 0, "M_cache": 0},
                    "selected_memory_sources": ["M_cur"],
                    "dedup_removed": 0,
                    "final_evidence_count": len(current_results),
                }
                result["selected_evidence"] = []
                result.setdefault("latency", {})["memory_router_ms"] = memory_router_ms
                result["latency"]["retrieval_planner_ms"] = retrieval_planner_ms
                result["latency"]["memory_fusion_ms"] = 0
                self.recent_queries.append(
                    {
                        "question": question,
                        "resolved_question": resolved_question,
                        "answer": result.get("answer"),
                        "retrieved_memory_ids": [],
                        "timestamps": result.get("timestamps", []),
                        "evidence_frames": result.get("evidence_frames", []),
                        "latency": result.get("latency", {}),
                        "image_evidence_enabled": bool(result.get("use_image_evidence")),
                        "image_paths_used": result.get("raw", {}).get("image_paths_used", []),
                        "cache_used": bool(interaction_enabled),
                        "cache_hit": bool(cache_context.get("cache_hit") and cache_context.get("is_followup")),
                        "created_at": utc_now_iso(),
                    }
                )
                _attach_memory_completeness(
                    result,
                    current_partial_diag,
                    attached_image_count=int(result.get("sent_image_count") or 0),
                )
                return self._finalize_interaction_cache(
                    result=result,
                    question=question,
                    resolved_question=resolved_question,
                    cache_mode=cache_mode,
                    interaction_enabled=interaction_enabled,
                    cache_write_enabled=cache_write_enabled,
                    cache_context=cache_context,
                )
            warnings = route_decision.setdefault("warnings", [])
            message = "current memory is stale or unavailable; falling back to short-term memory"
            if message not in warnings:
                warnings.append(message)
            memory_route = route_decision.setdefault("memory_route", {})
            memory_route["use_current"] = False
            memory_route["use_short_term"] = True
            if retrieval_mode == "current":
                retrieval_mode = "hybrid" if self.short_term_ready else "text_only"
                route_decision["retrieval_mode"] = retrieval_mode
        short_term_start = time.perf_counter()
        short_term_results = self._retrieve_short_term(resolved_question, route_decision, cache_context)
        short_term_retrieval_ms = _ms(short_term_start)
        sufficiency_start = time.perf_counter()
        if _env_bool("EM2MEM_RECENT_ST_PROGRESSIVE_ENABLED", True):
            recent_sufficiency = EvidenceSufficiencyEvaluator().evaluate(
                question=question,
                query_type=str(route_decision.get("query_type") or ""),
                short_term_results=short_term_results,
                current_results=current_results,
                explicit_long_term_override=explicit_long_term_request,
                query_constraints=route_decision.get("query_constraints"),
            )
        else:
            recent_sufficiency = {
                "enabled": False,
                "evaluated": False,
                "sufficient": False,
                "decision": "escalate_lt",
                "reason": "progressive_retrieval_disabled",
            }
        sufficiency_ms = _ms(sufficiency_start)
        _apply_current_tail_requirement(route_decision, recent_sufficiency, cache_context)
        apply_recent_recall_decision(route_decision, retrieval_plan, recent_sufficiency)
        partial_diag = _diagnose_partial_memory(
            question=question,
            route_decision=route_decision,
            current_results=current_results,
            short_term_results=short_term_results,
            memory_config=self.memory_config,
            visual_ready=self.visual_ready,
            long_term_ready=bool(self.latest_ready_memory_version),
        )
        _apply_image_fallback_to_route(route_decision, partial_diag)
        if partial_diag.get("prefer_fast_local") and not partial_diag.get("long_term_event_ready"):
            memory_route = route_decision.setdefault("memory_route", {})
            memory_route["use_long_term"] = False
            route_decision["partial_memory_fast_path"] = True
            route_decision["partial_memory_fast_path_reason"] = partial_diag.get("image_fallback_reason")
        use_image_evidence = bool(route_decision["use_image_evidence"])
        max_image_evidence = int(route_decision.get("max_image_evidence") or 0)
        pack_result: dict[str, Any] = {}
        packer = EvidencePacker(
            session_dir=self.session_dir,
            runtime_session_dir=getattr(self, "runtime_session_dir", self.session_dir),
        )
        memory_route = route_decision.get("memory_route") or {}
        if not memory_route.get("use_long_term"):
            fusion_start = time.perf_counter()
            memory_results = {
                "current_results": current_results,
                "short_term_results": short_term_results,
                "long_term_results": [],
                "text_results": [],
                "visual_results": [],
                "fused_results": [],
                "cache_context": cache_context,
            }
            fusion_result = self._fuse_memory_results(memory_results, route_decision, retrieval_plan, cache_context)
            memory_fusion_ms = _ms(fusion_start)
            pack_start = time.perf_counter()
            pack_result = packer.pack(
                query=question,
                route_decision=route_decision,
                retrieval_result={
                    **memory_results,
                    "current_context": current_context,
                    "current_selection": current_selection,
                    "evidence_frames": current_selection.get("evidence_frames", []) if current_selection else [],
                    "final_evidence": fusion_result.get("final_evidence", []),
                    "fusion_summary": fusion_result.get("fusion_summary", {}),
                },
                cache_context=cache_context,
            )
            pack_ms = _ms(pack_start)
            generation_start = time.perf_counter()
            final_raw_qa = self._generate_answer_from_evidence(
                question=resolved_question,
                retrieval_mode="memory_router",
                text_results=[],
                visual_results=[],
                fused_results=[],
                use_image_evidence=use_image_evidence,
                max_image_evidence=max_image_evidence,
                selected_image_paths=pack_result.get("selected_image_paths_for_mllm"),
                evidence_pack_summary=pack_result.get("evidence_pack_summary"),
                short_term_results=short_term_results,
                selected_evidence=pack_result.get("selected_evidence", []),
                stream_handler=stream_handler,
            )
            generation_ms = _ms(generation_start)
            image_count = sum(final_raw_qa.visual_event_image_counts.values())
            selected_evidence = pack_result.get("selected_evidence", [])
            timestamps = [
                {"start": ev.get("start_time"), "end": ev.get("end_time")}
                for ev in selected_evidence
                if ev.get("start_time") is not None or ev.get("end_time") is not None
            ]
            latency = dict(latency or {})
            latency.update({
                "router_ms": router_ms,
                "memory_router_ms": memory_router_ms,
                "retrieval_planner_ms": retrieval_planner_ms,
                "short_term_retrieval_ms": short_term_retrieval_ms,
                "recent_recall_sufficiency_ms": sufficiency_ms,
                "text_retrieval_ms": 0,
                "visual_retrieval_ms": 0,
                "fusion_ms": 0,
                "memory_fusion_ms": memory_fusion_ms,
                "evidence_pack_ms": pack_ms,
                "generation_ms": generation_ms,
                "query_ms": short_term_retrieval_ms + memory_fusion_ms + pack_ms + generation_ms,
                "image_evidence_enabled": bool(use_image_evidence),
                "image_blocks_count": image_count,
            })
            _attach_stream_latency(latency, getattr(final_raw_qa, "llm_debug", None))
            result = {
                "status": "ok",
                "session_id": self.session_id,
                "question": question,
                "resolved_question": resolved_question,
                "cache_used": bool(interaction_enabled),
                "cache_hit": bool(cache_context.get("cache_hit") and cache_context.get("is_followup")),
                "cache_mode": cache_mode,
                "cache_context": cache_context,
                "query_type": route_decision.get("query_type"),
                "memory_route": memory_route,
                "retrieval_plan": retrieval_plan.get("retrieval_plan", {}),
                "route_decision": route_decision,
                "recent_recall_sufficiency": recent_sufficiency,
                "retrieval_mode": retrieval_mode,
                "retrieval_mode_source": route_decision.get("retrieval_mode_source"),
                "long_term_ready": True,
                "short_term_ready": self.short_term_ready,
                "short_term_only": bool(short_term_results and not current_results),
                "short_term_results": short_term_results,
                "current_ready": self.current_ready,
                "current_used": bool(current_results),
                "current_stale": self.current_stale,
                "visual_embedding_ready": self.visual_ready,
                "visual_fallback": False,
                "use_image_evidence": bool(use_image_evidence),
                "use_image_evidence_source": route_decision.get("use_image_evidence_source"),
                "max_image_evidence": max_image_evidence,
                "sent_image_count": image_count,
                "answer": final_raw_qa.answer,
                "timestamps": timestamps,
                "evidence_frames": pack_result.get("selected_evidence_frames", []),
                "retrieved_memories": [],
                "supporting_semantic_facts": [],
                "text_results": [],
                "visual_results": [],
                "fused_results": [],
                "memory_results": memory_results,
                "fusion_summary": fusion_result.get("fusion_summary", {}),
                "selected_evidence": selected_evidence,
                "evidence_pack_summary": pack_result.get("evidence_pack_summary", {}),
                "warnings": route_decision.get("warnings", []),
                "latency": latency,
                "raw": {
                    "route_decision": route_decision,
                    "retrieval_plan": retrieval_plan.get("retrieval_plan", {}),
                    "runtime_state": runtime_state,
                    "recent_recall_sufficiency": recent_sufficiency,
                    "memory_results": memory_results,
                    "fusion_summary": fusion_result.get("fusion_summary", {}),
                    "cache_context": cache_context,
                    "evidence_pack_summary": pack_result.get("evidence_pack_summary", {}),
                    "image_selection_summary": pack_result.get("image_selection_summary", {}),
                    "model_response_text": final_raw_qa.model_response_text,
                    "error_debug": final_raw_qa.error_debug,
                    "fallback_used": final_raw_qa.fallback_used,
                    "llm_debug": final_raw_qa.llm_debug,
                },
            }
            _attach_memory_completeness(
                result,
                partial_diag,
                attached_image_count=sum(final_raw_qa.visual_event_image_counts.values()),
            )
            self.recent_queries.append(
                {
                    "question": question,
                    "resolved_question": resolved_question,
                    "answer": final_raw_qa.answer,
                    "retrieved_memory_ids": [],
                    "timestamps": timestamps,
                    "evidence_frames": result["evidence_frames"],
                    "latency": latency,
                    "image_evidence_enabled": bool(use_image_evidence),
                    "image_paths_used": final_raw_qa.image_paths_used,
                    "cache_used": bool(interaction_enabled),
                    "cache_hit": bool(cache_context.get("cache_hit") and cache_context.get("is_followup")),
                    "created_at": utc_now_iso(),
                }
            )
            return self._finalize_interaction_cache(
                result=result,
                question=question,
                resolved_question=resolved_question,
                cache_mode=cache_mode,
                interaction_enabled=interaction_enabled,
                cache_write_enabled=cache_write_enabled,
                cache_context=cache_context,
            )
        if retrieval_mode == "visual_only":
            result = self._query_visual_only(
                question=question,
                search_question=resolved_question,
                top_k=top_k,
                latency=latency,
                use_image_evidence=use_image_evidence,
                max_image_evidence=max_image_evidence,
                visual_top_k=visual_top_k,
                final_evidence_k=final_evidence_k,
                route_decision=route_decision,
                router_ms=router_ms,
                packer=packer,
                cache_context=cache_context,
                short_term_results=short_term_results,
                stream_handler=stream_handler,
            )
            return self._finalize_interaction_cache(
                result=result,
                question=question,
                resolved_question=resolved_question,
                cache_mode=cache_mode,
                interaction_enabled=interaction_enabled,
                cache_write_enabled=cache_write_enabled,
                cache_context=cache_context,
            )

        query_rag = _query_rag_helpers()
        _, _, _, _, transform_timestamp = _em2mem_classes(self.long_term_retrieval_scheme)
        query_start = time.perf_counter()
        self.touch()
        self.query_count += 1
        self.em2mem_memory.set_retrieval_top_k(
            episodic=text_top_k,
            semantic=max(text_top_k, 8),
            visual=min(max(text_top_k, 1), 5),
        )
        query_time_override = getattr(self, "query_time_override", None)
        effective_until_date = str(
            (query_time_override or {}).get("until_date")
            or self.query_args.get("until_date")
            or "DAY1"
        )
        effective_until_time = str(
            (query_time_override or {}).get("until_time")
            or self.query_args.get("until_time")
            or "23595999"
        )
        until_time = query_rag.build_until_timestamp(effective_until_date, effective_until_time)
        day_context_block = build_day_context_block(getattr(self, "day_context", None))
        comparison = None
        if not cache_context.get("is_followup"):
            comparison = comparison_vectors(self.em2mem_memory, resolved_question,
                                            route_decision.get("query_constraints") or {})
        comparison_ms = _ms(query_start) if comparison is not None else 0
        qa_result = None
        if (use_image_evidence and max_image_evidence and not cache_context.get("is_followup")
                and not day_context_block and not current_results and not short_term_results):
            qa_result = time_anchors(self.em2mem_memory, resolved_question,
                                     route_decision.get("query_constraints") or {}, until_time,
                                     self.evidence_by_doc_id)
        if qa_result is not None:
            qa_result.timing_ms["retrieval_ms"] = _ms(query_start)
        else:
            qa_result = self.em2mem_memory.answer(
                query=resolved_question,
                choices=None,
                until_time=until_time,
                answer_mode="open_ended",
                # Only retrieve long-term event anchors here; EvidencePacker selects final images later.
                use_image_evidence=False,
                max_image_frames=0,
                stream_handler=stream_handler,
                prompt_context=day_context_block or None,
                generate_answer=False,
                query_constraints=route_decision.get("query_constraints"),
            )
        em2mem_answer_ms = _ms(query_start)
        long_term_timing = _qa_timing_ms(qa_result)
        long_term_rag_ms = int(long_term_timing.get("retrieval_ms") or 0)
        long_term_selector_ms = int(long_term_timing.get("selector_ms") or 0)
        long_term_pack_ms = int(long_term_timing.get("pack_ms") or 0)
        long_term_retrieval_ms = long_term_rag_ms + long_term_selector_ms + long_term_pack_ms
        text_query_ms = long_term_retrieval_ms
        episodic_retrieval_debug = getattr(getattr(self.em2mem_memory, "episodic_memory", None), "last_retrieval_debug", {})

        selected_events, supporting_semantic_facts = collect_long_term_evidence(
            self.em2mem_memory, query_rag, qa_result, question, route_decision, self.evidence_by_doc_id,
            effective_until_time,
        )
        pool_size = len(selected_events)
        if comparison is not None:
            selected_events = shortlist(selected_events, self.em2mem_memory.episodic_memory, comparison,
                                        frame_index=getattr(self, "frame_index", None))
            long_term_retrieval_ms += comparison_ms
            text_query_ms += comparison_ms
        retrieved_items_summary = query_rag.summarize_retrieved_items(qa_result)
        timestamps = [_event_timestamps(event) for event in selected_events if isinstance(event, dict)]
        evidence_frames = self._build_evidence_frames(selected_events)
        retrieved_memories = self._build_retrieved_memories(selected_events)
        text_results = self._build_text_results(selected_events, retrieved_memories)
        visual_results: list[dict[str, Any]] = []
        fused_results: list[dict[str, Any]] = []
        visual_fallback = False
        visual_retrieval_ms = 0
        fusion_ms = 0
        final_answer = ""
        final_raw_qa = qa_result
        generation_ms: int | None = None

        if retrieval_mode == "hybrid":
            visual_start = time.perf_counter()
            if self.visual_ready:
                visual_results = self._retrieve_visual(resolved_question, visual_top_k)
            else:
                visual_fallback = True
            visual_retrieval_ms = _ms(visual_start)
            fusion_start = time.perf_counter()
            fused_results = self._fuse_results(
                text_results,
                visual_results,
                final_evidence_k=final_evidence_k,
                cache_context=cache_context,
            )
            evidence_frames = self._merge_evidence_frames(evidence_frames, fused_results)
            fusion_ms = _ms(fusion_start)

        memory_fusion_start = time.perf_counter()
        memory_results = {
            "current_results": current_results,
            "short_term_results": short_term_results,
            "long_term_results": fused_results or text_results,
            "text_results": text_results,
            "visual_results": visual_results,
            "fused_results": fused_results,
            "cache_context": cache_context,
        }
        fusion_result = self._fuse_memory_results(memory_results, route_decision, retrieval_plan, cache_context)
        memory_fusion_ms = _ms(memory_fusion_start)
        pack_start = time.perf_counter()
        pack_result = packer.pack(
            query=question,
            route_decision=route_decision,
            retrieval_result={
                "current_context": current_context,
                "current_selection": current_selection,
                "text_results": text_results,
                "visual_results": visual_results,
                "fused_results": fused_results,
                "evidence_frames": evidence_frames,
                "short_term_results": short_term_results,
                "frame_index": getattr(self, "frame_index", None),
                "comparison_vectors": comparison,
                "unique_time_lookup": qa_result.selector_reason == "unique_visual_time_windows",
                "final_evidence": fusion_result.get("final_evidence", []),
                "fusion_summary": fusion_result.get("fusion_summary", {}),
            },
            cache_context=cache_context,
        )
        text_results = pack_result["packed_text_results"]
        if retrieval_mode == "hybrid":
            fused_results = pack_result["packed_fused_results"]
        evidence_frames = pack_result["selected_evidence_frames"]
        pack_ms = _ms(pack_start)

        # The retriever runs with generate_answer=False. Long-term evidence
        # therefore needs the same primary generation as every other route.
        # The generator owns retries, text fallback and the final stream event.
        if text_results or fused_results or visual_results or short_term_results or current_results:
            generation_mode = retrieval_mode
            if retrieval_mode != "hybrid" and (short_term_results or current_results):
                generation_mode = f"{retrieval_mode}+short_term"
            generation_start = time.perf_counter()
            final_raw_qa = self._generate_answer_from_evidence(
                question=resolved_question,
                retrieval_mode=generation_mode,
                text_results=text_results,
                visual_results=visual_results,
                fused_results=fused_results,
                use_image_evidence=use_image_evidence,
                max_image_evidence=max_image_evidence,
                selected_image_paths=pack_result.get("selected_image_paths_for_mllm"),
                evidence_pack_summary=pack_result.get("evidence_pack_summary"),
                short_term_results=short_term_results,
                selected_evidence=pack_result.get("selected_evidence", []),
                stream_handler=stream_handler,
            )
            generation_ms = _ms(generation_start)
            final_answer = final_raw_qa.answer

        latency = dict(latency or {})
        latency["query_ms"] = text_query_ms + visual_retrieval_ms + fusion_ms
        latency["comparison_embedding_ms"] = comparison_ms
        latency["time_lookup"] = qa_result.selector_reason == "unique_visual_time_windows"
        latency["frame_lookup"] = pack_result["evidence_pack_summary"].get("frame_lookup", False)
        latency["candidate_count"] = pool_size
        latency["retained_count"] = len(selected_events)
        latency["long_term_pipeline_ms"] = long_term_retrieval_ms
        latency["router_ms"] = router_ms
        latency["memory_router_ms"] = memory_router_ms
        latency["retrieval_planner_ms"] = retrieval_planner_ms
        latency["text_retrieval_ms"] = text_query_ms
        latency["em2mem_answer_ms"] = em2mem_answer_ms
        latency["long_term_rag_ms"] = long_term_rag_ms
        latency["long_term_retrieval_ms"] = long_term_retrieval_ms
        latency["long_term_selector_ms"] = long_term_selector_ms
        latency["long_term_pack_ms"] = long_term_pack_ms
        latency["visual_retrieval_ms"] = visual_retrieval_ms
        latency["short_term_retrieval_ms"] = short_term_retrieval_ms
        latency["recent_recall_sufficiency_ms"] = sufficiency_ms
        latency["fusion_ms"] = fusion_ms
        latency["memory_fusion_ms"] = memory_fusion_ms
        latency["evidence_pack_ms"] = pack_ms
        latency["generation_ms"] = generation_ms
        latency["final_generation_ms"] = generation_ms
        latency["answer_generation_ms"] = generation_ms
        latency["image_evidence_enabled"] = bool(use_image_evidence)
        latency["image_blocks_count"] = sum(final_raw_qa.visual_event_image_counts.values())
        _attach_stream_latency(latency, final_raw_qa.llm_debug)

        raw_traceback = ""
        if isinstance(final_raw_qa.llm_debug, dict):
            raw_traceback = str(
                final_raw_qa.llm_debug.get("traceback")
                or final_raw_qa.llm_debug.get("em2mem_primary_traceback")
                or ""
            )

        raw = {
            "answer_mode_used": final_raw_qa.answer_mode,
            "qa_template_name": final_raw_qa.qa_template_name,
            "num_rounds": final_raw_qa.num_rounds,
            "round_history": qa_result.round_history,
            "selected_event_doc_ids": qa_result.selected_doc_ids,
            "selector_reason": qa_result.selector_reason,
            "recent_recall_sufficiency": recent_sufficiency,
            "supporting_semantic_fact_ids": qa_result.semantic_fact_ids,
            "visual_event_image_counts": final_raw_qa.visual_event_image_counts,
            "image_evidence_enabled": final_raw_qa.image_evidence_enabled,
            "image_mode_used": bool(use_image_evidence and sum(final_raw_qa.visual_event_image_counts.values()) > 0),
            "image_blocks_count": sum(final_raw_qa.visual_event_image_counts.values()),
            "image_paths_used": final_raw_qa.image_paths_used,
            "model_response_text": final_raw_qa.model_response_text,
            "error_debug": final_raw_qa.error_debug,
            "traceback": raw_traceback,
            "primary_error_debug": (
                final_raw_qa.llm_debug.get("em2mem_primary_error_debug", "")
                if isinstance(final_raw_qa.llm_debug, dict)
                else ""
            ),
            "fallback_used": final_raw_qa.fallback_used,
            "llm_debug": final_raw_qa.llm_debug,
            "router_input_summary": {
                "retrieval_mode": retrieval_mode,
                "use_image_evidence": use_image_evidence,
                "top_k": top_k,
                "visual_ready": self.visual_ready,
                "short_term_ready": self.short_term_ready,
                "current_ready": self.current_ready,
                "original_question": question,
                "resolved_question": resolved_question,
            },
            "route_decision": route_decision,
            "recent_recall_sufficiency": recent_sufficiency,
            "retrieval_plan": retrieval_plan.get("retrieval_plan", {}),
            "runtime_state": runtime_state,
            "memory_results": memory_results,
            "fusion_summary": fusion_result.get("fusion_summary", {}),
            "selected_evidence": pack_result.get("selected_evidence", []),
            "cache_context": cache_context,
            "evidence_pack_summary": pack_result.get("evidence_pack_summary", {}),
            "image_selection_summary": pack_result.get("image_selection_summary", {}),
            "episodic_retrieval_debug": episodic_retrieval_debug,
            "pipeline": {
                "pipeline_mode": self.memory_config.get("pipeline_mode", os.getenv("EM2MEM_PIPELINE_MODE", "mst")),
                "active_30s_source": self.memory_config.get("active_30s_source") or self.memory_config.get("em2mem_30s_input_source"),
                "episodic_source": self.memory_config.get("episodic_source"),
                "legacy_evidence_used": bool(self.memory_config.get("legacy_evidence_used") or self.memory_config.get("legacy_evidence_fallback_used")),
            },
            "mst_state": mst_state,
            "mcur_state": mcur_state,
            "selected_events": selected_events,
            "supporting_semantic_facts": supporting_semantic_facts,
            "retrieved_items_summary": retrieved_items_summary,
            "until_timestamp": until_time,
            "until_timestamp_str": transform_timestamp(str(until_time)),
            "query_time_override": query_time_override,
            "effective_until_date": effective_until_date,
            "effective_until_time": effective_until_time,
        }
        if day_context_block:
            raw["day_context_prompt"] = {
                "injected": True,
                "content": day_context_block,
            }
        result = {
            "status": "ok",
            "session_id": getattr(self, "requested_session_id", self.session_id),
            "question": question,
            "resolved_question": resolved_question,
            "cache_used": bool(interaction_enabled),
            "cache_hit": bool(cache_context.get("cache_hit") and cache_context.get("is_followup")),
            "cache_mode": cache_mode,
            "cache_context": cache_context,
            "query_type": route_decision.get("query_type"),
            "memory_route": route_decision.get("memory_route", {}),
            "retrieval_plan": retrieval_plan.get("retrieval_plan", {}),
            "route_decision": route_decision,
            "recent_recall_sufficiency": recent_sufficiency,
            "retrieval_mode": retrieval_mode,
            "retrieval_mode_source": route_decision.get("retrieval_mode_source"),
            "pipeline_mode": self.memory_config.get("pipeline_mode", os.getenv("EM2MEM_PIPELINE_MODE", "mst")),
            "active_30s_source": self.memory_config.get("active_30s_source") or self.memory_config.get("em2mem_30s_input_source"),
            "episodic_source": self.memory_config.get("episodic_source"),
            "legacy_evidence_used": bool(self.memory_config.get("legacy_evidence_used") or self.memory_config.get("legacy_evidence_fallback_used")),
            "long_term_ready": True,
            "short_term_ready": self.short_term_ready,
            "short_term_only": False,
            "short_term_results": short_term_results,
            "current_ready": self.current_ready,
            "current_used": bool(current_results),
            "current_stale": self.current_stale,
            "visual_embedding_ready": self.visual_ready,
            "visual_fallback": visual_fallback,
            "use_image_evidence": bool(use_image_evidence),
            "use_image_evidence_source": route_decision.get("use_image_evidence_source"),
            "max_image_evidence": max_image_evidence,
            "sent_image_count": sum(final_raw_qa.visual_event_image_counts.values()),
            "answer": final_answer,
            "timestamps": timestamps,
            "evidence_frames": evidence_frames,
            "retrieved_memories": retrieved_memories,
            "supporting_semantic_facts": supporting_semantic_facts,
            "text_results": text_results,
            "visual_results": visual_results,
            "fused_results": fused_results,
            "memory_results": memory_results,
            "fusion_summary": fusion_result.get("fusion_summary", {}),
            "selected_evidence": pack_result.get("selected_evidence", []),
            "evidence_pack_summary": pack_result.get("evidence_pack_summary", {}),
            "episodic_retrieval_debug": episodic_retrieval_debug,
            "warnings": route_decision.get("warnings", []),
            "latency": latency,
            "raw": raw,
            "timing": {
                "long_term": long_term_timing,
                "long_term_retrieval_ms": long_term_retrieval_ms,
                "final_generation_ms": generation_ms,
            },
        }
        _attach_memory_completeness(
            result,
            partial_diag,
            attached_image_count=sum(final_raw_qa.visual_event_image_counts.values()),
        )
        self.recent_queries.append(
            {
                "question": question,
                "resolved_question": resolved_question,
                "answer": final_answer,
                "retrieved_memory_ids": [m["memory_id"] for m in retrieved_memories],
                "timestamps": timestamps,
                "evidence_frames": evidence_frames,
                "latency": latency,
                "image_evidence_enabled": bool(use_image_evidence),
                "image_paths_used": final_raw_qa.image_paths_used,
                "cache_used": bool(interaction_enabled),
                "cache_hit": bool(cache_context.get("cache_hit") and cache_context.get("is_followup")),
                "created_at": utc_now_iso(),
            }
        )
        return self._finalize_interaction_cache(
            result=result,
            question=question,
            resolved_question=resolved_question,
            cache_mode=cache_mode,
            interaction_enabled=interaction_enabled,
            cache_write_enabled=cache_write_enabled,
            cache_context=cache_context,
        )

    def _finalize_interaction_cache(
        self,
        result: dict[str, Any],
        question: str,
        resolved_question: str,
        cache_mode: str,
        interaction_enabled: bool,
        cache_write_enabled: bool,
        cache_context: dict[str, Any],
    ) -> dict[str, Any]:
        _finalize_cache_result(
            result, question=question, resolved_question=resolved_question,
            cache_mode=cache_mode, interaction_enabled=interaction_enabled,
            cache_write_enabled=cache_write_enabled, cache_context=cache_context,
            interaction_cache=self.interaction_cache,
        )
        result.setdefault("memory_component_versions", self._memory_component_versions())
        result["raw"].setdefault("memory_component_versions", self._memory_component_versions())
        return result

    def _query_visual_only(
        self,
        question: str,
        search_question: str,
        top_k: int,
        latency: dict[str, Any] | None,
        use_image_evidence: bool,
        max_image_evidence: int,
        visual_top_k: int,
        final_evidence_k: int,
        route_decision: dict[str, Any],
        router_ms: int,
        packer: EvidencePacker,
        cache_context: dict[str, Any] | None = None,
        short_term_results: list[dict[str, Any]] | None = None,
        stream_handler: Any = None,
    ) -> dict[str, Any]:
        short_term_results = short_term_results or []
        if not self.visual_ready:
            result = self.query(
                question=question,
                top_k=top_k,
                latency=latency,
                use_image_evidence=use_image_evidence,
                max_image_frames=max_image_evidence,
                retrieval_mode="text_only",
                use_interaction_cache=False,
                cache_mode="off",
            )
            result["retrieval_mode"] = "visual_only"
            result["visual_fallback"] = True
            result["visual_embedding_ready"] = False
            result["visual_results"] = []
            result["fused_results"] = []
            return result

        self.touch()
        self.query_count += 1
        visual_start = time.perf_counter()
        visual_results = self._retrieve_visual(search_question, max(visual_top_k, top_k))
        visual_retrieval_ms = _ms(visual_start)
        fusion_start = time.perf_counter()
        fused_results = self._fuse_results([], visual_results, final_evidence_k=final_evidence_k, cache_context=cache_context)
        evidence_frames = self._merge_evidence_frames([], fused_results)
        fusion_ms = _ms(fusion_start)
        pack_start = time.perf_counter()
        pack_result = packer.pack(
            query=question,
            route_decision=route_decision,
            retrieval_result={
                "text_results": [],
                "visual_results": visual_results,
                "fused_results": fused_results,
                "evidence_frames": evidence_frames,
                "short_term_results": short_term_results,
            },
            cache_context=cache_context,
        )
        fused_results = pack_result["packed_fused_results"]
        evidence_frames = pack_result["selected_evidence_frames"]
        pack_ms = _ms(pack_start)
        qa_start = time.perf_counter()
        final_raw_qa = self._generate_answer_from_evidence(
            question=search_question,
            retrieval_mode="visual_only",
            text_results=[],
            visual_results=visual_results,
            fused_results=fused_results,
            use_image_evidence=use_image_evidence,
            max_image_evidence=max_image_evidence,
            selected_image_paths=pack_result.get("selected_image_paths_for_mllm"),
            evidence_pack_summary=pack_result.get("evidence_pack_summary"),
            short_term_results=short_term_results,
            stream_handler=stream_handler,
        )
        generation_ms = _ms(qa_start)
        timestamps = self._timestamps_from_visual_results(fused_results)
        retrieved_memories = self._retrieved_memories_from_fused(fused_results)
        image_count = sum(final_raw_qa.visual_event_image_counts.values())
        latency = dict(latency or {})
        latency.update({
            "query_ms": visual_retrieval_ms + fusion_ms + generation_ms,
            "router_ms": router_ms,
            "text_retrieval_ms": 0,
            "visual_retrieval_ms": visual_retrieval_ms,
            "fusion_ms": fusion_ms,
            "evidence_pack_ms": pack_ms,
            "generation_ms": generation_ms,
            "image_evidence_enabled": bool(use_image_evidence),
            "image_blocks_count": image_count,
        })
        result = {
            "status": "ok",
            "session_id": self.session_id,
            "question": question,
            "resolved_question": search_question,
            "cache_used": bool((cache_context or {}).get("cache_hit")),
            "cache_hit": bool((cache_context or {}).get("cache_hit") and (cache_context or {}).get("is_followup")),
            "cache_context": cache_context or {},
            "query_type": route_decision.get("query_type"),
            "memory_route": route_decision.get("memory_route", {}),
            "retrieval_plan": route_decision.get("retrieval_plan", {}),
            "route_decision": route_decision,
            "retrieval_mode": "visual_only",
            "retrieval_mode_source": route_decision.get("retrieval_mode_source"),
            "pipeline_mode": self.memory_config.get("pipeline_mode", os.getenv("EM2MEM_PIPELINE_MODE", "mst")),
            "active_30s_source": self.memory_config.get("active_30s_source") or self.memory_config.get("em2mem_30s_input_source"),
            "episodic_source": self.memory_config.get("episodic_source"),
            "legacy_evidence_used": bool(self.memory_config.get("legacy_evidence_used") or self.memory_config.get("legacy_evidence_fallback_used")),
            "visual_embedding_ready": self.visual_ready,
            "long_term_ready": True,
            "short_term_ready": self.short_term_ready,
            "short_term_only": False,
            "short_term_results": short_term_results,
            "visual_fallback": False,
            "use_image_evidence": bool(use_image_evidence),
            "use_image_evidence_source": route_decision.get("use_image_evidence_source"),
            "max_image_evidence": max_image_evidence,
            "sent_image_count": image_count,
            "answer": final_raw_qa.answer,
            "timestamps": timestamps,
            "evidence_frames": evidence_frames,
            "retrieved_memories": retrieved_memories,
            "supporting_semantic_facts": [],
            "text_results": [],
            "visual_results": visual_results,
            "fused_results": fused_results,
            "memory_results": {
                "current_results": [],
                "short_term_results": short_term_results,
                "long_term_results": fused_results or visual_results,
                "cache_context": cache_context or {},
            },
            "fusion_summary": {
                "selected_memory_sources": ["M_lt"] if (fused_results or visual_results) else [],
                "final_evidence_count": len(fused_results),
                "dedup_removed": 0,
            },
            "selected_evidence": pack_result.get("selected_evidence", []),
            "evidence_pack_summary": pack_result.get("evidence_pack_summary", {}),
            "latency": latency,
            "raw": {
                "answer_mode_used": final_raw_qa.answer_mode,
                "qa_template_name": final_raw_qa.qa_template_name,
                "num_rounds": final_raw_qa.num_rounds,
                "round_history": final_raw_qa.round_history,
                "selected_event_doc_ids": final_raw_qa.selected_doc_ids,
                "selector_reason": final_raw_qa.selector_reason,
                "supporting_semantic_fact_ids": final_raw_qa.semantic_fact_ids,
                "visual_event_image_counts": final_raw_qa.visual_event_image_counts,
                "image_evidence_enabled": final_raw_qa.image_evidence_enabled,
                "image_mode_used": bool(use_image_evidence and image_count > 0),
                "image_blocks_count": image_count,
                "image_paths_used": final_raw_qa.image_paths_used,
                "model_response_text": final_raw_qa.model_response_text,
                "error_debug": final_raw_qa.error_debug,
                "fallback_used": final_raw_qa.fallback_used,
                "llm_debug": final_raw_qa.llm_debug,
                "router_input_summary": {
                    "retrieval_mode": "visual_only",
                    "use_image_evidence": use_image_evidence,
                    "visual_ready": self.visual_ready,
                    "short_term_ready": self.short_term_ready,
                    "original_question": question,
                    "resolved_question": search_question,
                },
                "route_decision": route_decision,
                "retrieval_plan": route_decision.get("retrieval_plan", {}),
                "cache_context": cache_context or {},
                "evidence_pack_summary": pack_result.get("evidence_pack_summary", {}),
                "image_selection_summary": pack_result.get("image_selection_summary", {}),
            },
        }
        _emit_stream_event(
            stream_handler,
            {
                "type": "final",
                "stage": "complete",
                "text": final_raw_qa.answer,
                "answer": final_raw_qa.answer,
                "raw": result.get("raw", {}),
                "latency": latency,
            },
        )
        self.recent_queries.append({
            "question": question,
            "resolved_question": search_question,
            "answer": final_raw_qa.answer,
            "retrieved_memory_ids": [m["memory_id"] for m in retrieved_memories],
            "timestamps": timestamps,
            "evidence_frames": evidence_frames,
            "latency": latency,
            "image_evidence_enabled": bool(use_image_evidence),
            "image_paths_used": final_raw_qa.image_paths_used,
            "cache_hit": bool((cache_context or {}).get("cache_hit") and (cache_context or {}).get("is_followup")),
            "created_at": utc_now_iso(),
        })
        return result

    def _generate_answer_from_evidence(
        self,
        question: str,
        retrieval_mode: str,
        text_results: list[dict[str, Any]],
        visual_results: list[dict[str, Any]],
        fused_results: list[dict[str, Any]],
        use_image_evidence: bool,
        max_image_evidence: int,
        selected_image_paths: list[str] | None = None,
        evidence_pack_summary: dict[str, Any] | None = None,
        short_term_results: list[dict[str, Any]] | None = None,
        selected_evidence: list[dict[str, Any]] | None = None,
        stream_handler: Any = None,
    ) -> Any:
        from em2mem.memory.utils import QAResult, RetrievedItem

        image_paths_used: list[str] = []
        image_warnings: list[str] = []
        if use_image_evidence:
            if selected_image_paths is not None:
                image_paths_used = list(selected_image_paths)
            else:
                image_paths_used, image_warnings = self._select_generation_image_paths(
                    visual_results=visual_results,
                    fused_results=fused_results,
                    max_image_evidence=max_image_evidence,
                )
            image_paths_used = image_paths_used[:_effective_total_image_limit(max_image_evidence)]
        image_labels = [image_evidence_label(path, selected_evidence or []) for path in image_paths_used]
        evidence_budget: dict[str, Any] = {}
        prompt_args = dict(
            question=question,
            retrieval_mode=retrieval_mode,
            text_results=text_results,
            visual_results=visual_results,
            fused_results=fused_results,
            short_term_results=short_term_results or [],
            selected_evidence=selected_evidence or [],
            query_constraints={**((evidence_pack_summary or {}).get("query_constraints") or {}),
                               "referenced_time_ranges": (evidence_pack_summary or {}).get("cache_referenced_time_ranges", [])},
            image_paths=image_paths_used,
            image_labels=image_labels,
            token_budget=((evidence_pack_summary or {}).get("budget") or {}).get("tokens"),
            frame_lookup=bool((evidence_pack_summary or {}).get("frame_lookup")),
            evidence_budget=evidence_budget,
        )
        prompt_text = self._build_visual_answer_prompt(**prompt_args)
        direct_ids = evidence_budget.get("direct_capture_ids") or []
        user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
        runtime_dir = getattr(self, "runtime_session_dir", self.session_dir)
        for rel_path, label in zip(image_paths_used, image_labels):
            base_dir = runtime_dir if _image_path_runtime_scoped(rel_path) else self.session_dir
            if label.get("evidence_id") in direct_ids:
                label = {key: label[key] for key in ("evidence_id", "source", "capture_time_seconds")}
            user_content.append({"type": "text", "text": json.dumps(label, ensure_ascii=False)})
            user_content.append({"type": "image", "image": base_dir / rel_path})

        messages = [
            {
                "role": "system",
                "content": (
                    "Answer the user's question using only the provided long-video evidence. "
                    "If evidence is insufficient, say what is uncertain. "
                    f"{_answer_language_instruction()}"
                ),
            },
            {"role": "user", "content": user_content},
        ]
        fallback_used = False
        error_debug = ""
        llm_debug: dict[str, Any] = {
            "retrieval_mode": retrieval_mode,
            "visual_results_count": len(visual_results),
            "fused_results_count": len(fused_results),
            "short_term_results_count": len(short_term_results or []),
            "selected_evidence_count": len(selected_evidence or []),
            "image_warnings": image_warnings,
            "evidence_pack_summary": evidence_pack_summary or {},
            "actual_prompt_text": prompt_text,
            "evidence_text_budget": evidence_budget,
            "actual_image_paths": list(image_paths_used),
            "image_labels": image_labels,
            "evidence_validation": validate_evidence(question, selected_evidence or [], image_labels, (evidence_pack_summary or {}).get("query_constraints")),
        }
        answer_attempts = _env_int("EM2MEM_QUERY_ANSWER_RETRIES", 3)
        _emit_stream_event(stream_handler, {"type": "progress", "stage": "generating", "reset_answer": True})
        try:
            if callable(stream_handler):
                on_chunk, stream_timing = _make_timed_chunk_handler(stream_handler, stage="answer")
                answer, primary_debug = _llm_stream_with_retries(
                    self.em2mem_memory.respond_llm_model,
                    messages,
                    answer_attempts,
                    on_chunk=on_chunk,
                )
                primary_debug["stream_timing"] = stream_timing
            else:
                answer, primary_debug = _llm_generate_with_retries(
                    self.em2mem_memory.respond_llm_model,
                    messages,
                    answer_attempts,
                )
            llm_debug["primary_generation"] = primary_debug
        except Exception as exc:
            primary_traceback = traceback.format_exc()
            error_debug = f"{type(exc).__name__}: {exc}\n{primary_traceback}"
            llm_debug["primary_error"] = error_debug
            llm_debug["traceback"] = primary_traceback
            llm_debug["primary_failure"] = failure_details(exc)
            if use_image_evidence and allow_text_fallback(exc):
                fallback_used = True
                _emit_stream_event(stream_handler, {"type": "progress", "stage": "text_fallback", "reset_answer": True})
                try:
                    if direct_ids:
                        # Restore event text when the pixels cannot be delivered.
                        prompt_text = self._build_visual_answer_prompt(**{
                            **prompt_args, "image_paths": [], "image_labels": [], "evidence_budget": None})
                        llm_debug["fallback_prompt_text"] = prompt_text
                    if callable(stream_handler):
                        on_chunk, stream_timing = _make_timed_chunk_handler(stream_handler, stage="answer")
                        answer, fallback_debug = _llm_stream_with_retries(
                            self.em2mem_memory.respond_llm_model,
                            prompt_text,
                            answer_attempts,
                            on_chunk=on_chunk,
                        )
                        fallback_debug["stream_timing"] = stream_timing
                    else:
                        answer, fallback_debug = _llm_generate_with_retries(
                            self.em2mem_memory.respond_llm_model,
                            prompt_text,
                            answer_attempts,
                        )
                    llm_debug["fallback_text_only_debug"] = fallback_debug
                except Exception as fallback_exc:
                    llm_debug["fallback_failure"] = failure_details(fallback_exc)
                    fallback_traceback = traceback.format_exc()
                    error_debug += f"\nfallback={type(fallback_exc).__name__}: {fallback_exc}\n{fallback_traceback}"
                    answer = _build_local_evidence_answer(
                        question=question,
                        text_results=text_results,
                        visual_results=visual_results,
                        fused_results=fused_results,
                        short_term_results=short_term_results or [],
                    )
                    llm_debug["fallback_traceback"] = fallback_traceback
                    llm_debug["local_fallback_used"] = True
            else:
                fallback_used = True
                llm_debug["text_fallback_skipped"] = not allow_text_fallback(exc)
                answer = _build_local_evidence_answer(
                    question=question,
                    text_results=text_results,
                    visual_results=visual_results,
                    fused_results=fused_results,
                    short_term_results=short_term_results or [],
                )
                llm_debug["local_fallback_used"] = True

        if llm_debug.get("local_fallback_used"):
            llm_debug["generation_status"] = "local_evidence_summary"
        elif fallback_used:
            llm_debug["generation_status"] = "text_only_success"
        else:
            llm_debug["generation_status"] = "multimodal_success" if image_paths_used else "text_success"
        if fallback_used:
            llm_debug["attempted_image_paths"] = list(image_paths_used)
            image_paths_used = []
            llm_debug["actual_image_paths"] = []
        selected_doc_ids = []
        for item in text_results:
            eid = item.get("memory_id") or item.get("evidence_doc_id") or item.get("segment_id")
            if eid:
                selected_doc_ids.append(str(eid))
        for result in fused_results:
            text = result.get("text") or {}
            if isinstance(text, dict) and text.get("memory_id"):
                selected_doc_ids.append(str(text["memory_id"]))
            for item in result.get("visual_items", []) or []:
                eid = item.get("evidence_doc_id") or item.get("segment_id")
                if eid:
                    selected_doc_ids.append(str(eid))
        selected_doc_ids = list(dict.fromkeys(selected_doc_ids))
        _emit_stream_event(
            stream_handler,
            {
                "type": "final",
                "stage": "answer",
                "text": answer,
                "answer": answer,
                "retrieval_mode": retrieval_mode,
                "generation_status": llm_debug.get("generation_status"),
            },
        )
        return QAResult(
            question=question,
            answer=answer,
            retrieved_items=[
                RetrievedItem(
                    memory_type="visual" if retrieval_mode == "visual_only" else "hybrid",
                    content=prompt_text,
                    query=question,
                    round_num=1,
                )
            ],
            round_history=[
                {
                    "round_num": 1,
                    "decision": "search",
                    "memory_type": retrieval_mode,
                    "search_query": question,
                    "retrieved_content": f"visual={len(visual_results)} fused={len(fused_results)}",
                }
            ],
            num_rounds=1,
            answer_mode="open_ended",
            qa_template_name=f"online_{retrieval_mode}",
            selected_doc_ids=selected_doc_ids,
            selector_reason="Online visual/hybrid retrieval evidence package.",
            semantic_fact_ids=[],
            visual_event_image_counts={"visual_retrieval": len(image_paths_used)} if use_image_evidence else {},
            image_evidence_enabled=bool(use_image_evidence),
            image_paths_used=image_paths_used,
            model_response_text=answer,
            error_debug=error_debug,
            fallback_used=fallback_used,
            llm_debug=llm_debug,
        )

    _build_visual_answer_prompt = staticmethod(build_visual_answer_prompt)

    def _select_generation_image_paths(
        self,
        visual_results: list[dict[str, Any]],
        fused_results: list[dict[str, Any]],
        max_image_evidence: int,
    ) -> tuple[list[str], list[str]]:
        max_image_evidence = _effective_total_image_limit(max_image_evidence)
        if max_image_evidence <= 0:
            return [], []
        per_evidence_image_limit = max(1, _env_int("EM2MEM_IMAGES_PER_EVIDENCE_LIMIT", 3))
        candidates: list[dict[str, Any]] = []
        for fused in sorted(fused_results, key=lambda x: -_safe_float(x.get("fused_score"))):
            for item in sorted(fused.get("visual_items", []) or [], key=lambda x: -_safe_float(x.get("visual_score") or x.get("score"))):
                candidate = dict(item)
                candidate["fused_score"] = fused.get("fused_score")
                candidates.append(candidate)
        candidates.extend(sorted(visual_results, key=lambda x: -_safe_float(x.get("visual_score") or x.get("score"))))

        selected: list[str] = []
        warnings: list[str] = []
        seen_paths: set[str] = set()
        seen_segments: dict[str, int] = {}
        for item in candidates:
            rel_path = str(item.get("image_path") or "")
            if not rel_path or rel_path in seen_paths:
                continue
            segment_id = _canonical_segment_id(item.get("segment_id") or item.get("evidence_doc_id"))
            if seen_segments.get(segment_id, 0) >= per_evidence_image_limit:
                continue
            base_dir = getattr(self, "runtime_session_dir", self.session_dir) if _image_path_runtime_scoped(rel_path) else self.session_dir
            abs_path = base_dir / rel_path
            if not abs_path.exists():
                warnings.append(f"missing image: {rel_path}")
                continue
            selected.append(rel_path)
            seen_paths.add(rel_path)
            seen_segments[segment_id] = seen_segments.get(segment_id, 0) + 1
            if len(selected) >= max_image_evidence:
                break
        return selected, warnings

    def _timestamps_from_visual_results(self, fused_results: list[dict[str, Any]]) -> list[dict[str, float]]:
        timestamps: list[dict[str, float]] = []
        seen: set[tuple[float, float]] = set()
        for fused in fused_results:
            items = fused.get("visual_items", []) or []
            if not items:
                continue
            item = items[0]
            start = _safe_float(item.get("start_time"), _safe_float(item.get("timestamp")))
            end = _safe_float(item.get("end_time"), start)
            pair = (start, end)
            if pair not in seen:
                seen.add(pair)
                timestamps.append({"start": start, "end": end})
        return timestamps

    def _retrieved_memories_from_fused(self, fused_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        memories: list[dict[str, Any]] = []
        for fused in fused_results:
            items = fused.get("visual_items", []) or []
            item = items[0] if items else {}
            memory_id = item.get("evidence_doc_id") or item.get("segment_id") or item.get("visual_id")
            memories.append({
                "memory_id": memory_id,
                "segment_id": item.get("segment_id"),
                "score": fused.get("fused_score"),
                "caption": item.get("segment_caption") or item.get("keyframe_caption") or "",
                "evidence_doc_id": item.get("evidence_doc_id"),
                "start_time": item.get("start_time"),
                "end_time": item.get("end_time"),
            })
        return memories

    def _build_text_results(self, selected_events: list[dict[str, Any]], retrieved_memories: list[dict[str, Any]]) -> list[dict[str, Any]]:
        results = []
        for idx, event in enumerate(selected_events):
            doc_id = str(event.get("doc_id") or "")
            canonical_doc_id = _canonical_segment_id(doc_id)
            evidence = self.evidence_by_doc_id.get(doc_id) or self.evidence_by_doc_id.get(canonical_doc_id) or {}
            segment_id = evidence.get("segment_id") if isinstance(evidence, dict) and evidence.get("segment_id") else canonical_doc_id or doc_id
            canonical_segment_id = _canonical_segment_id(segment_id)
            results.append({
                "memory_id": doc_id,
                "segment_id": segment_id,
                "canonical_segment_id": canonical_segment_id,
                "evidence_doc_id": evidence.get("evidence_doc_id", doc_id) if isinstance(evidence, dict) else doc_id,
                "caption": event.get("text", ""),
                "start_time": event.get("start_time"),
                "end_time": event.get("end_time"),
                "score": _safe_float(event.get("score")) if event.get("score") is not None else None,
                "raw_score": event.get("raw_score"),
                "retrieval_rank": idx + 1,
                "supplemental": bool(event.get("supplemental")),
                "score_policy": event.get("score_policy") or "unspecified",
                "score_provenance": event.get("score_provenance") or "unspecified",
                "supplement_match_score": event.get("supplement_match_score"),
                "requirement_support": event.get("requirement_support") or {},
                "semantic_score": _safe_float(event.get("semantic_score")),
                **content_fields({**event, "metadata": {**(event.get("metadata") or {}), **evidence}}),
                "keyframe_paths": list(event.get("keyframe_paths", []) or []),
            })
        return results

    def _retrieve_visual(self, question: str, top_k: int) -> list[dict[str, Any]]:
        if not self.visual_ready or self.visual_index is None:
            return []
        runtime = get_global_vlm2vec_runtime(
            backend=self.memory_config.get("visual_embedding_backend"),
            model_path=self.memory_config.get("visual_embedding_model"),
        )
        query_vec = runtime.encode_texts([question])
        query_vec = l2_normalize(query_vec)
        scores, indices = self.visual_index.search(query_vec, top_k)
        row_to_visual_id = self.visual_id_mapping.get("row_to_visual_id", {})
        results = []
        if len(indices) == 0:
            return results
        for score, row in zip(scores[0].tolist(), indices[0].tolist()):
            if row < 0:
                continue
            visual_id = row_to_visual_id.get(str(row)) or row_to_visual_id.get(row)
            item = self.visual_items.get(str(visual_id))
            if not item:
                continue
            result = dict(item)
            result["score"] = float(score)
            result["visual_score"] = float(score)
            result["image_path"] = str(item.get("image_path") or "")
            result["canonical_segment_id"] = _canonical_segment_id(item.get("segment_id") or item.get("evidence_doc_id"))
            results.append(result)
        return self._normalize_visual_scores(results)

    def _normalize_visual_scores(self, results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        if not results:
            return results
        for r in results:
            score = float(r.get("score") or 0.0)
            r["raw_score"] = score
            r["score"] = max(0.0, min(1.0, score))
            r["score_policy"] = "nonnegative_cosine"
            r["visual_score"] = r["score"]
        return results

    def _fuse_results(
        self,
        text_results: list[dict[str, Any]],
        visual_results: list[dict[str, Any]],
        final_evidence_k: int,
        cache_context: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        cache_context = cache_context or {}
        by_segment: dict[str, dict[str, Any]] = {}
        for item in text_results:
            seg = _canonical_segment_id(item.get("canonical_segment_id") or item.get("segment_id") or item.get("evidence_doc_id") or item.get("memory_id"))
            by_segment.setdefault(seg, {"segment_id": seg, "canonical_segment_id": seg, "text_score": 0.0, "visual_score": 0.0, "text": item, "visual_items": []})
            by_segment[seg]["text_score"] = max(float(by_segment[seg]["text_score"]), float(item.get("score") or 0.0))
            if by_segment[seg].get("text") is None:
                by_segment[seg]["text"] = item
        for item in visual_results:
            seg = _canonical_segment_id(item.get("canonical_segment_id") or item.get("segment_id") or item.get("evidence_doc_id") or item.get("visual_id"))
            by_segment.setdefault(seg, {"segment_id": seg, "canonical_segment_id": seg, "text_score": 0.0, "visual_score": 0.0, "text": None, "visual_items": []})
            by_segment[seg]["visual_score"] = max(float(by_segment[seg]["visual_score"]), float(item.get("visual_score") or item.get("score") or 0.0))
            by_segment[seg]["visual_items"].append(item)
        fused = []
        for seg, item in by_segment.items():
            text_score = float(item["text_score"])
            visual_score = float(item["visual_score"])
            fused_score = 0.6 * text_score + 0.4 * visual_score
            cache_boost, cache_reasons = self._cache_boost_for_segment(seg, item, cache_context)
            fused_score = min(1.0, fused_score + cache_boost)
            # Keep enough visual candidates for the per-evidence three-frame
            # budget; the evidence packer applies the request-wide cap later.
            best_visual = sorted(item["visual_items"], key=lambda x: -float(x.get("visual_score") or 0.0))[:3]
            fused.append({
                "segment_id": seg,
                "canonical_segment_id": seg,
                "text_score": text_score,
                "visual_score": visual_score,
                "fused_score": fused_score,
                "cache_boost": cache_boost,
                "cache_match_reasons": cache_reasons,
                "text": item.get("text"),
                "visual_items": best_visual,
                "has_text": item.get("text") is not None,
                "visual_item_count": len(item.get("visual_items", []) or []),
            })
        fused.sort(key=lambda x: -float(x.get("fused_score") or 0.0))
        return fused[:max(final_evidence_k, 1)]

    def _cache_boost_for_segment(
        self,
        segment_id: str,
        fused_item: dict[str, Any],
        cache_context: dict[str, Any],
    ) -> tuple[float, list[str]]:
        if not has_valid_binding(cache_context):
            return 0.0, []
        reasons: list[str] = []
        boost = 0.0
        canonical = _canonical_segment_id(segment_id)
        referenced_segments = {
            _canonical_segment_id(value)
            for value in cache_context.get("referenced_segment_ids", []) or []
            if value
        }
        referenced_memories = {
            _canonical_segment_id(value)
            for value in cache_context.get("referenced_memory_ids", []) or []
            if value
        }
        if canonical in referenced_segments or canonical in referenced_memories:
            boost += 0.16
            reasons.append("referenced_segment")

        text = fused_item.get("text") or {}
        start = end = None
        if isinstance(text, dict):
            start = _hhmmssff_to_seconds(text.get("start_time", "0"))
            end = _hhmmssff_to_seconds(text.get("end_time", "0"))
        elif fused_item.get("visual_items"):
            visual = fused_item["visual_items"][0]
            start = _safe_float(visual.get("start_time"), _safe_float(visual.get("timestamp")))
            end = _safe_float(visual.get("end_time"), start)
        if start is not None and end is not None:
            for window in cache_context.get("referenced_time_ranges", []) or []:
                w_start = _safe_float(window.get("start"))
                w_end = _safe_float(window.get("end"), w_start)
                if max(start, w_start) <= min(end, w_end):
                    boost += 0.1
                    reasons.append("referenced_time_overlap")
                    break

        entity_terms = []
        for entity in cache_context.get("referenced_entities", []) or []:
            for key in ("canonical_name", "name", "entity_key"):
                value = entity.get(key) if isinstance(entity, dict) else None
                if value:
                    entity_terms.append(str(value).lower())
        if entity_terms:
            haystack = json.dumps(fused_item, ensure_ascii=False, default=str).lower()
            if any(term and term in haystack for term in entity_terms):
                boost += 0.08
                reasons.append("referenced_entity")

        return min(boost, 0.25), reasons

    def _merge_evidence_frames(self, base_frames: list[dict[str, Any]], fused_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
        frames = list(base_frames)
        seen = {str(f.get("path")) for f in frames if f.get("path")}
        for fused in fused_results:
            for item in fused.get("visual_items", []) or []:
                path = str(item.get("image_path") or "")
                if not path or path in seen:
                    continue
                seen.add(path)
                segment_id = str(
                    item.get("canonical_segment_id")
                    or item.get("segment_id")
                    or fused.get("canonical_segment_id")
                    or fused.get("segment_id")
                    or path
                )
                frames.append({
                    "path": path,
                    "timestamp": (
                        _normalize_keyframe_timestamp(item.get("timestamp"), path)
                        if item.get("timestamp") is not None
                        else _keyframe_timestamp(path)
                    ),
                    "caption": item.get("keyframe_caption", ""),
                    "visual_score": item.get("visual_score"),
                    "fused_score": fused.get("fused_score"),
                    "segment_id": segment_id,
                    "canonical_segment_id": _canonical_segment_id(segment_id),
                    "source": "hybrid_retrieval",
                })
        return frames

    def _build_evidence_frames(self, selected_events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        frames: list[dict[str, Any]] = []
        seen = set()
        for event in selected_events:
            doc_id = str(event.get("doc_id") or "")
            evidence = self.evidence_by_doc_id.get(doc_id) or self.evidence_by_doc_id.get(_canonical_segment_id(doc_id)) or {}
            segment_id = str(
                (evidence.get("segment_id") if isinstance(evidence, dict) else None)
                or event.get("segment_id")
                or event.get("canonical_segment_id")
                or doc_id
            )
            canonical_segment_id = _canonical_segment_id(segment_id)
            frame_by_path = {}
            if isinstance(evidence, dict):
                for item in evidence.get("keyframe_captions", []) or []:
                    if isinstance(item, dict) and item.get("path"):
                        frame_by_path[str(item["path"])] = item
            for path in event.get("keyframe_paths", []) or []:
                path = str(path)
                if not path or path in seen:
                    continue
                seen.add(path)
                evidence_frame = frame_by_path.get(path)
                frames.append(
                    {
                        "path": path,
                        "timestamp": _keyframe_timestamp(path, evidence_frame),
                        "caption": str((evidence_frame or {}).get("caption", event.get("keyframe_caption", "")) or ""),
                        "segment_id": segment_id,
                        "canonical_segment_id": canonical_segment_id,
                    }
                )
        return frames

    def _build_retrieved_memories(self, selected_events: list[dict[str, Any]]) -> list[dict[str, Any]]:
        memories = []
        for idx, event in enumerate(selected_events):
            if not isinstance(event, dict):
                continue
            doc_id = event.get("doc_id") or f"selected_{idx}"
            canonical_doc_id = _canonical_segment_id(doc_id)
            evidence = self.evidence_by_doc_id.get(str(doc_id)) or self.evidence_by_doc_id.get(canonical_doc_id) or {}
            segment_id = evidence.get("segment_id") if isinstance(evidence, dict) and evidence.get("segment_id") else canonical_doc_id or doc_id
            memories.append(
                {
                    "memory_id": doc_id,
                    "segment_id": segment_id,
                    "canonical_segment_id": _canonical_segment_id(segment_id),
                    "score": None,
                    "caption": event.get("text", ""),
                    "evidence_doc_id": evidence.get("evidence_doc_id", doc_id) if isinstance(evidence, dict) else doc_id,
                    "start_time": event.get("start_time"),
                    "end_time": event.get("end_time"),
                }
            )
        return memories

    def runtime_info(self) -> dict[str, Any]:
        episodic_memory = getattr(self.em2mem_memory, "episodic_memory", None)
        semantic_memory = getattr(self.em2mem_memory, "semantic_memory", None)
        episodic_counts: dict[str, int] = {}
        indexed_counts: dict[str, int] = {}
        hipporag_counts: dict[str, Any] = {}
        if episodic_memory is not None:
            for granularity in getattr(episodic_memory, "granularities", []) or []:
                episodic_counts[granularity] = len(getattr(episodic_memory, "captions", {}).get(granularity, []) or [])
                indexed_counts[granularity] = len(getattr(episodic_memory, "indexed_entries", {}).get(granularity, []) or [])
            for granularity, hipporag in (getattr(episodic_memory, "hipporag", {}) or {}).items():
                try:
                    hipporag_counts[granularity] = {
                        "ready_to_retrieve": bool(getattr(hipporag, "ready_to_retrieve", False)),
                        "passages": len(hipporag.chunk_embedding_store.get_all_ids()),
                        "entities": len(hipporag.entity_embedding_store.get_all_ids()),
                        "facts": len(hipporag.fact_embedding_store.get_all_ids()),
                        "graph_nodes": hipporag.graph.vcount(),
                    }
                except Exception as exc:
                    hipporag_counts[granularity] = {"error": f"{type(exc).__name__}: {exc}"}
        semantic_count = 0
        if semantic_memory is not None:
            semantic_count = len(
                getattr(semantic_memory, "indexed_entries", [])
                or getattr(semantic_memory, "triple_id_to_entry", {})
                or getattr(semantic_memory, "memory_entries", [])
                or getattr(semantic_memory, "facts", [])
                or []
            )
        return {
            "session_id": self.session_id,
            "memory_config_path": str(self.memory_config_path),
            "memory_config_mtime": self.memory_config_mtime,
            "pipeline_mode": self.memory_config.get("pipeline_mode"),
            "active_30s_source": self.memory_config.get("active_30s_source") or self.memory_config.get("em2mem_30s_input_source"),
            "episodic_source": self.memory_config.get("episodic_source"),
            "legacy_evidence_used": bool(self.memory_config.get("legacy_evidence_used") or self.memory_config.get("legacy_evidence_fallback_used")),
            "em2mem_update_mode": self.memory_config.get("em2mem_update_mode"),
            "strict_load_only": self.strict_load_only,
            "preload_status": self.preload_status,
            "latest_ready_memory_version": self.latest_ready_memory_version,
            "building_memory_version": self.building_memory_version,
            "active_query_memory_version": self.active_query_memory_version,
            "memory_build_state": self.memory_config.get("memory_build_state"),
            "memory_component_versions": self._memory_component_versions(),
            "loaded_document_counts": {
                "episodic_captions": episodic_counts,
                "episodic_indexed": indexed_counts,
                "semantic_facts": semantic_count,
                "visual_items": len(self.visual_items),
                "visual_evidence": len(self.visual_evidence_data),
            },
            "hipporag_cache_counts": hipporag_counts,
            "using_stale_while_building": bool(
                self.building_memory_version
                and self.active_query_memory_version
                and int(self.building_memory_version) > int(self.active_query_memory_version)
            ),
            "loaded_at": self.loaded_at,
            "last_accessed_at": self.last_accessed_at,
            "query_count": self.query_count,
            "visual_ready": self.visual_ready,
            "visual_item_count": len(self.visual_items),
            "visual_embedding_model": self.visual_embedding_model,
            "visual_version": self.visual_version,
            "short_term_ready": self.short_term_ready,
            "mst_version": self.mst_version,
            "mst_loaded_at": self.mst_loaded_at,
            "mst_state": self.mst_store.get_state(),
            "current_ready": self.current_ready,
            "current_stale": self.current_stale,
            "mcur_version": self.mcur_version,
            "mcur_loaded_at": self.mcur_loaded_at,
            "mcur_state": self.mcur_store.get_state(),
            "recent_queries": list(self.recent_queries),
            "interaction_cache": self.interaction_cache.summary(),
        }


def load_query_engine(
    session_id: str,
    sessions_root: Path = storage_settings.sessions_root(),
    long_term_retrieval_scheme: str | None = None,
    memory_config_override: tuple[Path, dict[str, Any]] | None = None,
    *, preload_frames: bool = False, snapshot_vectors=None,
) -> LoadedQueryEngine:
    query_rag = _query_rag_helpers()
    long_term_retrieval_scheme = normalize_long_term_retrieval_scheme(long_term_retrieval_scheme)
    EmbeddingModel, LLMModel, PromptTemplateManager, EM2Memory, _ = _em2mem_classes(long_term_retrieval_scheme)
    session_dir = sessions_root / session_id
    if not session_dir.exists():
        raise FileNotFoundError(f"session not found: {session_dir}")
    if memory_config_override is None:
        memory_config_path, config = _load_memory_config(session_dir)
    else:
        memory_config_path, override_config = memory_config_override
        config = dict(override_config)
        if not memory_config_path.exists():
            raise FileNotFoundError(f"memory config override not found: {memory_config_path}")
        if config.get("status") != "memory_ready":
            raise RuntimeError("memory is not ready")
    config["long_term_retrieval_scheme"] = long_term_retrieval_scheme
    strict_load_only = _env_bool("EM2MEM_QUERY_STRICT_LOAD_ONLY", True)
    latest_ready_memory_version = _memory_version_from_config(config)
    building_memory_version = None
    try:
        building_memory_version = int(config.get("building_memory_version")) if config.get("building_memory_version") is not None else None
    except Exception:
        building_memory_version = None
    if strict_load_only and not latest_ready_memory_version:
        raise RuntimeError("no ready long-term memory snapshot for strict load-only query")
    query_args = dict(config.get("query_rag_args", {}) or {})
    subject = str(query_args.get("subject") or session_id)
    retriever_model_name = query_model_for("retriever")
    respond_model_name = query_model_for("long_term")

    episodic_caption_root = _session_path(session_dir, query_args.get("episodic_caption_root"))
    episodic_sidecar_root = _session_path(session_dir, query_args.get("episodic_sidecar_root"))
    semantic_root = _session_path(session_dir, query_args.get("semantic_root"))
    visual_root = _session_path(session_dir, query_args.get("visual_root"))
    visual_evidence_file = _session_path(session_dir, query_args.get("visual_evidence_file"))
    if not episodic_caption_root or not episodic_sidecar_root or not semantic_root:
        raise RuntimeError("memory_config query_rag_args are incomplete")

    embedding_model = EmbeddingModel()
    answer_retries = _env_int("EM2MEM_QUERY_ANSWER_RETRIES", 3)
    retriever_llm_model = LLMModel(
        model_name=retriever_model_name,
        provider="openai",
        max_retries=answer_retries,
        session_scoped=bool(session_model_name()),
        api_key=external_openai_api_key(),
        base_url=external_openai_base_url(),
        local_mode=False,
    )
    respond_llm_model = LLMModel(
        model_name=respond_model_name,
        provider="openai",
        fps=1,
        max_retries=answer_retries,
        **answer_openai_client_kwargs(),
    )
    prompt_template_manager = PromptTemplateManager()
    em2mem_memory = EM2Memory(
        embedding_model=embedding_model,
        retriever_llm_model=retriever_llm_model,
        respond_llm_model=respond_llm_model,
        prompt_template_manager=prompt_template_manager,
        max_rounds=1,
        max_errors=3,
        episodic_cache_tag=f"online_{session_id}",
    )

    episodic_caption_files = query_rag.filter_existing_files(
        query_rag.build_episodic_caption_file_map(episodic_caption_root, subject)
    )
    if "30sec" not in episodic_caption_files:
        raise FileNotFoundError("30sec caption file is required.")
    skip_episodic_sidecar = _env_bool("EM2MEM_SKIP_EPISODIC_SIDECAR", False)
    if skip_episodic_sidecar:
        episodic_triplet_files = {}
        episodic_graph_files = {}
        config["episodic_sidecar_load_skipped"] = True
    else:
        episodic_triplet_files, episodic_graph_files = query_rag.build_episodic_sidecar_file_maps(
            episodic_sidecar_root,
            retriever_model_name,
        )
        episodic_triplet_files = query_rag.filter_existing_files(episodic_triplet_files)
        episodic_graph_files = query_rag.filter_existing_files(episodic_graph_files)
    semantic_path = None
    semantic_results = []
    try:
        semantic_path = query_rag.resolve_semantic_path(semantic_root, retriever_model_name)
    except FileNotFoundError as exc:
        config["semantic_memory_ready"] = False
        config["semantic_load_warning"] = str(exc)
    if semantic_path and Path(semantic_path).exists():
        semantic_results = query_rag.load_json(semantic_path)
    elif semantic_path:
        semantic_results = []
        config["semantic_memory_ready"] = False
        config["semantic_load_warning"] = f"semantic memory file missing: {semantic_path}"
    inferred_visual_evidence = query_rag.infer_visual_evidence_file(
        episodic_caption_root=episodic_caption_root,
        subject=subject,
        user_specified=visual_evidence_file,
    )
    visual_evidence_data = query_rag.load_json(inferred_visual_evidence or episodic_caption_files["30sec"])
    visual_embeddings_path = None
    if visual_root:
        candidate_visual_path = Path(visual_root) / "visual_embeddings.pkl"
        if candidate_visual_path.exists():
            visual_embeddings_path = str(candidate_visual_path)

    em2mem_memory.load_episodic_captions(caption_files=episodic_caption_files)
    if episodic_triplet_files or episodic_graph_files:
        em2mem_memory.load_episodic_sidecar(
            triplet_files=episodic_triplet_files,
            graph_files=episodic_graph_files,
        )
    _configure_semantic_embedding_cache(em2mem_memory, semantic_path, session_dir)
    em2mem_memory.load_semantic_triples(data=semantic_results)
    # Loaded engines are replaced on snapshot publication. Standalone memories
    # may still mutate entries in place and retain full signature validation.
    if config.get("latest_snapshot_path"):
        em2mem_memory.semantic_memory.immutable_snapshot = True
    em2mem_memory.load_visual_clips(
        embeddings_path=visual_embeddings_path,
        clips_data=visual_evidence_data,
    )
    if hasattr(em2mem_memory.visual_memory, "set_base_dir"):
        em2mem_memory.visual_memory.set_base_dir(session_dir)
    until_time = query_rag.build_until_timestamp(
        str(query_args.get("until_date") or "DAY1"),
        str(query_args.get("until_time") or "23595999"),
    )
    frame_index = None
    if preload_frames:
        from .frame_index import index_with_frames
        if snapshot_vectors is not None and embedding_model.text_backend == "openai":
            em2mem_memory.episodic_memory.snapshot_vectors = snapshot_vectors
            em2mem_memory.semantic_memory.snapshot_vectors = snapshot_vectors
        try:
            frame_index = index_with_frames(em2mem_memory, until_time, visual_evidence_data)
        finally:
            # A leased engine must not retain the working set of a stopped stream.
            em2mem_memory.episodic_memory.snapshot_vectors = None
            em2mem_memory.semantic_memory.snapshot_vectors = None
    else:
        em2mem_memory.index(until_time)

    visual_ready = False
    visual_items: dict[str, dict[str, Any]] = {}
    visual_id_mapping: dict[str, Any] = {}
    visual_index: VisualSearchIndex | None = None
    visual_embedding_model = None
    visual_version = int(config.get("visual_version") or 0)
    if config.get("visual_embedding_ready"):
        try:
            visual_items_path = _session_config_path(session_dir, config, "visual_items_path")
            visual_mapping_path = _session_config_path(session_dir, config, "visual_id_mapping_path")
            visual_faiss_path = _session_config_path(session_dir, config, "visual_faiss_path")
            if not visual_items_path or not visual_mapping_path or not visual_faiss_path:
                raise FileNotFoundError("visual index paths are incomplete in memory_config.json")
            if not visual_items_path.exists() or not visual_mapping_path.exists() or not visual_faiss_path.exists():
                raise FileNotFoundError("visual index files are missing")
            visual_item_list = read_visual_items(visual_items_path)
            visual_items = {str(item.get("visual_id")): item for item in visual_item_list if item.get("visual_id")}
            visual_id_mapping = read_json(visual_mapping_path, default={})
            if not isinstance(visual_id_mapping, dict):
                visual_id_mapping = {}
            visual_index = load_visual_index(visual_faiss_path)
            visual_ready = True
            visual_embedding_model = str(config.get("visual_embedding_model") or "")
        except Exception as exc:
            config["visual_embedding_ready"] = False
            config["visual_embedding_error"] = f"failed to load visual index: {exc}"

    _mark_active_query_component_versions(
        session_dir,
        config,
        active_query_memory_version=latest_ready_memory_version,
    )

    engine = LoadedQueryEngine(
        session_id=session_id,
        session_dir=session_dir,
        memory_config_path=memory_config_path,
        memory_config=config,
        em2mem_memory=em2mem_memory,
        query_args=query_args,
        visual_evidence_data=visual_evidence_data,
        semantic_path=semantic_path,
        visual_ready=visual_ready,
        visual_items=visual_items,
        visual_id_mapping=visual_id_mapping,
        visual_index=visual_index,
        visual_embedding_model=visual_embedding_model,
        visual_version=visual_version,
        strict_load_only=strict_load_only,
        latest_ready_memory_version=latest_ready_memory_version,
        building_memory_version=building_memory_version,
        active_query_memory_version=latest_ready_memory_version,
        preload_status="loaded",
        long_term_retrieval_scheme=long_term_retrieval_scheme,
    )
    engine.frame_index = frame_index
    return engine


def _get_short_term_answer_model() -> Any:
    model_name = query_model_for("current")
    retries = _env_int("EM2MEM_MCUR_ANSWER_MODEL_RETRIES", 3, "EM2MEM_QUERY_ANSWER_RETRIES")
    client_kwargs = answer_openai_client_kwargs()
    key = (
        model_name, retries, client_kwargs["base_url"], client_kwargs["local_mode"],
        hashlib.sha256(str(client_kwargs["api_key"] or "").encode()).hexdigest(),
    )
    if session := query_model.get():
        from em2mem.llm import LLMModel
        return session.answer_client(LLMModel, retries)
    if key not in _SHORT_TERM_ANSWER_MODELS:
        _, LLMModel, _, _, _ = _em2mem_classes()
        _SHORT_TERM_ANSWER_MODELS[key] = LLMModel(
            model_name=model_name,
            provider="openai",
            fps=1,
            max_retries=retries,
            **client_kwargs,
        )
    return _SHORT_TERM_ANSWER_MODELS[key]


def _answer_current_memory(
    *,
    session_id: str,
    session_dir: Path,
    question: str,
    resolved_question: str,
    route_decision: dict[str, Any],
    cache_context: dict[str, Any],
    latency: dict[str, Any],
    router_ms: int,
    long_term_ready: bool,
    short_term_ready: bool,
    cache_used: bool,
    cache_hit: bool,
    cache_mode: str,
    total_start: float | None = None,
    day_context: dict[str, Any] | None = None,
    stream_handler: Any = None,
) -> dict[str, Any]:
    store = MCurStore(session_dir)
    current_context = store.get_current_context()
    constraints = resolve_query_constraints(question, query_constraints=route_decision.get("query_constraints"), latest=observed_query_time(current_context.get("state") or current_context))
    route_decision["query_constraints"] = constraints
    if constraint_window(constraints):
        current_context["frames"] = [frame for frame in current_context.get("frames", []) if overlaps(frame.get("timestamp"), frame.get("timestamp"), constraint_window(constraints))]
        if not current_context["frames"]:
            return {"status": "not_ready", "session_id": session_id, "question": question,
                    "message": "No saved current frame matches the requested instant or interval.",
                    "query_constraints": constraints, "evidence_frames": []}
    if not current_context.get("mcur_ready") or current_context.get("is_stale"):
        return {
            "status": "not_ready",
            "session_id": session_id,
            "question": question,
            "resolved_question": resolved_question,
            "message": "current memory is stale or unavailable",
            "current_ready": bool(current_context.get("mcur_ready")),
            "current_used": False,
            "current_stale": bool(current_context.get("is_stale", True)),
            "long_term_ready": long_term_ready,
            "short_term_ready": short_term_ready,
        }

    current_image_cap = max(0, _env_int("EM2MEM_MCUR_MAX_QUERY_IMAGES", 3))
    try:
        requested_max_images = int(route_decision.get("max_image_evidence")) if route_decision.get("max_image_evidence") is not None else current_image_cap
    except Exception:
        requested_max_images = current_image_cap
    max_images = min(max(0, requested_max_images), current_image_cap)
    max_frames = int(route_decision.get("evidence_frames_k") or _env_int("EM2MEM_MCUR_MAX_EVIDENCE_FRAMES", 5))
    use_image = bool(route_decision.get("use_image_evidence", True))
    if not use_image and route_decision.get("use_image_evidence_source") != "user_override" and _is_visual_event_question(question, route_decision.get("query_type")):
        use_image = True
        fallback_max_images = max(0, _env_int("EM2MEM_MCUR_VISUAL_FALLBACK_MAX_IMAGES", 3))
        max_images = min(max(max_images, fallback_max_images), current_image_cap, max(0, requested_max_images))
        route_decision["use_image_evidence"] = True
        route_decision["use_image_evidence_source"] = "auto_current_visual_question"
    route_decision["max_image_evidence"] = max_images
    selection = MCurFrameSelector().select_frames_for_query(
        current_context,
        resolved_question,
        max_images=max_images,
        max_frames=max_frames,
    )
    pack_start = time.perf_counter()
    packer = EvidencePacker(session_dir=session_dir)
    pack_result = packer.pack(
        query=question,
        route_decision=route_decision,
        retrieval_result={
            "current_context": current_context,
            "current_selection": selection,
            "text_results": [],
            "visual_results": [],
            "fused_results": [],
            "evidence_frames": selection.get("evidence_frames", []),
            "short_term_results": [],
        },
        cache_context=cache_context,
    )
    pack_ms = _ms(pack_start)
    selected_image_paths = list(pack_result.get("selected_image_paths_for_mllm") or [])[
        :_effective_total_image_limit(max_images)
    ]
    if not use_image:
        selected_image_paths = []

    day_context_block = build_day_context_block(day_context)
    prompt_text = build_current_prompt(resolved_question, current_context, selection)
    prompt_text += "\nQuery constraints: " + json.dumps(constraints, ensure_ascii=False)
    if day_context_block:
        prompt_text = f"{day_context_block}\n\n{prompt_text}"
    user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    current_image_labels = []
    for rel_path in selected_image_paths:
        frame = next((frame for frame in selection.get("evidence_frames", []) if frame.get("path") == rel_path), {})
        label = {"source": "M_cur", "capture_time_seconds": frame.get("timestamp"), "role": frame.get("role"), "current_time_seconds": (current_context.get("state") or {}).get("current_time"), "image_path": rel_path}
        current_image_labels.append(label)
        user_content.append({"type": "text", "text": json.dumps(label, ensure_ascii=False)})
        user_content.append({"type": "image", "image": session_dir / rel_path})
    messages = [
        {
            "role": "system",
            "content": "Answer current-perception questions using only the current rolling video memory and attached frames.",
        },
        {"role": "user", "content": user_content},
    ]
    generation_start = time.perf_counter()
    fallback_used = False
    answer_debug: dict[str, Any] = {
        "image_paths_used": selected_image_paths,
        "image_labels": current_image_labels,
        "actual_prompt_text": prompt_text,
        "selection_reason": selection.get("selection_reason"),
    }
    error_debug = ""
    _emit_stream_event(stream_handler, {"type": "progress", "stage": "generating", "reset_answer": True})
    try:
        if callable(stream_handler):
            on_chunk, stream_timing = _make_timed_chunk_handler(stream_handler, stage="answer")
            answer, llm_debug = _llm_stream_with_retries(
                _get_short_term_answer_model(),
                messages if selected_image_paths else prompt_text,
                _env_int("EM2MEM_MCUR_ANSWER_RETRIES", 1),
                on_chunk=on_chunk,
            )
            llm_debug["stream_timing"] = stream_timing
        else:
            answer, llm_debug = _llm_generate_with_retries(
                _get_short_term_answer_model(),
                messages if selected_image_paths else prompt_text,
                _env_int("EM2MEM_MCUR_ANSWER_RETRIES", 1),
            )
        answer_debug["llm_debug"] = llm_debug
    except Exception as exc:
        fallback_used = True
        error_debug = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        answer_debug["error_debug"] = error_debug
        answer_debug["primary_failure"] = failure_details(exc)
        if selected_image_paths and allow_text_fallback(exc):
            _emit_stream_event(stream_handler, {"type": "progress", "stage": "text_fallback", "reset_answer": True})
            try:
                if callable(stream_handler):
                    on_chunk, stream_timing = _make_timed_chunk_handler(stream_handler, stage="answer")
                    answer, fallback_debug = _llm_stream_with_retries(
                        _get_short_term_answer_model(),
                        prompt_text,
                        _env_int("EM2MEM_MCUR_ANSWER_RETRIES", 1),
                        on_chunk=on_chunk,
                    )
                    fallback_debug["stream_timing"] = stream_timing
                else:
                    answer, fallback_debug = _llm_generate_with_retries(
                        _get_short_term_answer_model(),
                        prompt_text,
                        _env_int("EM2MEM_MCUR_ANSWER_RETRIES", 1),
                    )
                answer_debug["text_only_fallback_debug"] = fallback_debug
            except Exception as fallback_exc:
                answer_debug["fallback_failure"] = failure_details(fallback_exc)
                answer_debug["text_only_fallback_error"] = f"{type(fallback_exc).__name__}: {fallback_exc}"
                answer_debug["local_fallback_used"] = True
                answer = build_local_current_answer(resolved_question, current_context, selection)
        else:
            answer_debug["local_fallback_used"] = True
            answer = build_local_current_answer(resolved_question, current_context, selection)
    answer_debug["generation_status"] = ("local_evidence_summary" if answer_debug.get("local_fallback_used") else "text_only_success" if fallback_used else "multimodal_success" if selected_image_paths else "text_success")
    if fallback_used:
        answer_debug["attempted_image_paths"] = list(selected_image_paths)
        answer_debug["attempted_image_labels"] = current_image_labels
        answer_debug["image_labels"] = []
        selected_image_paths = []
        answer_debug["image_paths_used"] = []
    generation_ms = _ms(generation_start)

    state = current_context.get("state") or {}
    open_event = current_context.get("open_event") or {}
    current_context_public = {
        "window_start_time": state.get("window_start_time"),
        "window_end_time": state.get("window_end_time"),
        "current_time": state.get("current_time"),
        "open_event": open_event,
        "selected_frame_count": len(selection.get("evidence_frames", []) or []),
        "transcript": current_context.get("transcript", ""),
    }
    if day_context:
        current_context_public["day_context"] = day_context
    evidence_frames = pack_result.get("selected_evidence_frames", selection.get("evidence_frames", []))
    current_memory_results = {
        "current_results": [{"current_context": current_context_public, "current_selection": selection}],
        "short_term_results": [],
        "long_term_results": [],
        "cache_context": cache_context,
    }
    current_fusion_summary = {
        "input_counts": {"M_cur": 1, "M_st": 0, "M_lt": 0, "M_cache": 0},
        "selected_memory_sources": ["M_cur"],
        "dedup_removed": 0,
        "final_evidence_count": 1,
    }
    latency = dict(latency or {})
    latency.update(
        {
            "router_ms": router_ms,
            "text_retrieval_ms": 0,
            "visual_retrieval_ms": 0,
            "short_term_retrieval_ms": 0,
            "fusion_ms": 0,
            "evidence_pack_ms": pack_ms,
            "generation_ms": generation_ms,
            "query_ms": generation_ms + pack_ms,
            "image_evidence_enabled": bool(use_image),
            "image_blocks_count": len(selected_image_paths),
        }
    )
    _attach_stream_latency(latency, answer_debug)
    if total_start is not None:
        latency["total_ms"] = _ms(total_start)
    result = {
        "status": "ok",
        "session_id": session_id,
        "question": question,
        "resolved_question": resolved_question,
        "cache_used": cache_used,
        "cache_hit": cache_hit,
        "cache_mode": cache_mode,
        "cache_context": cache_context,
        "query_type": route_decision.get("query_type"),
        "memory_route": route_decision.get("memory_route", {}),
        "retrieval_plan": route_decision.get("retrieval_plan", {}),
        "route_decision": route_decision,
        "retrieval_mode": "current",
        "retrieval_mode_source": route_decision.get("retrieval_mode_source"),
        "long_term_ready": long_term_ready,
        "short_term_ready": short_term_ready,
        "short_term_only": False,
        "short_term_results": [],
        "current_ready": True,
        "current_used": True,
        "current_stale": False,
        "current_context": current_context_public,
        "visual_embedding_ready": False,
        "visual_fallback": False,
        "use_image_evidence": bool(use_image),
        "use_image_evidence_source": route_decision.get("use_image_evidence_source"),
        "max_image_evidence": max_images,
        "sent_image_count": len(selected_image_paths),
        "memory_completeness": "provisional_only" if not long_term_ready else "partial",
        "used_image_fallback": bool(selected_image_paths),
        "image_fallback_reason": "current_only",
        "image_fallback_reasons": ["current_only"],
        "attached_image_count": len(selected_image_paths),
        "provisional_event_count": 0,
        "answer": answer,
        "timestamps": [
            {
                "start": state.get("window_start_time"),
                "end": state.get("window_end_time"),
            }
        ],
        "evidence_frames": evidence_frames,
        "retrieved_memories": [],
        "supporting_semantic_facts": [],
        "text_results": [],
        "visual_results": [],
        "fused_results": [],
        "memory_results": current_memory_results,
        "fusion_summary": current_fusion_summary,
        "selected_evidence": [],
        "evidence_pack_summary": pack_result.get("evidence_pack_summary", {}),
        "warnings": route_decision.get("warnings", []),
        "latency": latency,
        "raw": {
            "route_decision": route_decision,
            "retrieval_plan": route_decision.get("retrieval_plan", {}),
            "cache_context": cache_context,
            "memory_results": current_memory_results,
            "fusion_summary": current_fusion_summary,
            "current_context": current_context_public,
            "current_selection": selection,
            "evidence_pack_summary": pack_result.get("evidence_pack_summary", {}),
            "image_selection_summary": pack_result.get("image_selection_summary", {}),
            "image_mode_used": bool(use_image and selected_image_paths),
            "image_paths_used": selected_image_paths,
            "model_response_text": answer,
            "error_debug": error_debug,
            "fallback_used": fallback_used,
            "answer_debug": answer_debug,
        },
    }
    if day_context_block:
        result["day_context"] = day_context
        result["raw"]["day_context_prompt"] = {"injected": True, "content": day_context_block}
    _emit_stream_event(
        stream_handler,
        {
            "type": "final",
            "stage": "complete",
            "text": answer,
            "answer": answer,
            "raw": result.get("raw", {}),
            "latency": latency,
        },
    )
    return result


def _query_short_term_only(
    *,
    session_id: str,
    question: str,
    sessions_root: Path,
    top_k: int,
    latency: dict[str, Any],
    retrieval_mode: str,
    use_image_evidence: Any,
    max_image_evidence: int | None,
    text_top_k: int | None,
    visual_top_k: int | None,
    final_evidence_k: int | None,
    use_interaction_cache: bool,
    cache_mode: str,
    memory_mode: str = "auto",
    use_current: bool | None = None,
    use_short_term: bool | None = None,
    use_long_term: bool | None = None,
    debug_router: bool = False,
    long_term_retrieval_scheme: str | None = None,
    total_start: float = 0.0,
    day_context: dict[str, Any] | None = None,
    stream_handler: Any = None,
    query_constraints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    long_term_retrieval_scheme = normalize_long_term_retrieval_scheme(long_term_retrieval_scheme)
    session_dir = sessions_root / session_id
    store = MSTStore(session_dir)
    retriever = MSTRetriever(store)
    current_store = MCurStore(session_dir)
    current_state = current_store.get_state()
    observed_cutoff = observed_query_time({
        **current_state, "mst_time_span": store.get_state().get("active_time_span") or [],
    })
    constraints = resolve_query_constraints(question, query_constraints=query_constraints, latest=observed_cutoff)
    current_ready = _is_current_memory_ready(current_store, current_state)
    current_stale = current_store.is_stale(current_state)
    synthetic_open_event = _frame_open_event_synthetic_evidence(session_dir)
    interaction_cache = InteractionCache(session_id=session_id, session_dir=session_dir)
    cache_mode, interaction_enabled, cache_read_enabled, cache_write_enabled = _interaction_cache_policy(use_interaction_cache, cache_mode)
    cache_context: dict[str, Any] = {"cache_hit": False, "is_followup": False, "reason": "no cache context", "confidence": 0.0}
    resolved_question = question
    if cache_read_enabled:
        cache_context = CoreferenceResolver().resolve(
            question, interaction_cache, latest_seconds=observed_cutoff, query_constraints=constraints
        )
        resolved_question = resolved_search_question(question, cache_context)
    cache_context = _normalize_frame_timestamps_in_context(cache_context)
    cache_context["query_constraints"] = constraints
    route_start = time.perf_counter()
    route_decision = QueryRouter().route(
        question,
        request_options={
            "retrieval_mode": retrieval_mode,
            "use_image_evidence": use_image_evidence,
            "max_image_evidence": max_image_evidence,
            "top_k": top_k,
            "text_top_k": text_top_k,
            "visual_top_k": visual_top_k or 8,
            "final_evidence_k": final_evidence_k,
            "memory_mode": memory_mode,
            "use_current": use_current,
            "use_short_term": use_short_term,
            "use_long_term": use_long_term,
            "long_term_retrieval_scheme": long_term_retrieval_scheme,
        },
        session_context={
            "visual_ready": False,
            "short_term_ready": bool(store.is_ready() or synthetic_open_event),
            "current_ready": current_ready,
            "current_stale": current_stale,
            "long_term_ready": False,
            "session_id": session_id,
        },
        cache_context=cache_context,
        query_constraints=constraints,
    )
    decision = MemoryRouter().route(question, {
        "use_current": use_current, "use_short_term": use_short_term,
        "use_long_term": use_long_term, "use_interaction_cache": interaction_enabled,
    }, {
        "current_ready": current_ready, "current_stale": current_stale,
        "short_term_ready": bool(store.is_ready() or synthetic_open_event), "long_term_ready": False,
        "mcur_time_span": [current_state.get("window_start_time", 0), current_state.get("current_time", 0)],
        "mst_time_span": (store.get_state().get("active_time_span") or [0, current_state.get("current_time", 0)]),
    }, cache_context, query_constraints=constraints)
    route_decision.update({key: decision[key] for key in ("memory_route", "query_type", "query_constraints")})
    constraints = decision["query_constraints"]
    cache_context["query_constraints"] = constraints
    router_ms = _ms(route_start)
    query_type = route_decision.get("query_type")
    allowed = route_decision.get("memory_route", {}).get("use_short_term") or route_decision.get("memory_route", {}).get("use_current")
    any_evidence_available = bool(store.is_ready() or synthetic_open_event or (current_ready and not current_stale))
    if not allowed and any_evidence_available and use_short_term is not False and use_current is not False:
        route_decision.setdefault("warnings", []).append("preferred memory is not ready; using available current/short-term fallback")
        memory_route = route_decision.setdefault("memory_route", {})
        if synthetic_open_event or store.is_ready():
            memory_route["use_short_term"] = True
        elif current_ready and not current_stale:
            memory_route["use_current"] = True
        allowed = True
    if not allowed:
        status = _status_not_ready(session_dir)
        status.update(
            {
                "session_id": session_id,
                "long_term_ready": False,
                "short_term_ready": store.is_ready(),
                "short_term_only": False,
                "message": "long-term memory is not ready for this query type",
                "route_decision": route_decision,
                "memory_route": route_decision.get("memory_route", {}),
            }
        )
        return status

    # Use the same independent ST budget while long-term memory is still
    # building; the legacy router's fallback limit must not silently win.
    decision["memory_route"] = route_decision.get("memory_route") or {}
    retrieval_plan = RetrievalPlanner().plan(decision, {
        "top_k": top_k, "text_top_k": text_top_k, "visual_top_k": visual_top_k,
        "final_evidence_k": final_evidence_k, "retrieval_mode": retrieval_mode,
        "use_image_evidence": use_image_evidence, "max_image_evidence": max_image_evidence,
    }, {
        "current_ready": current_ready, "current_stale": current_stale,
        "short_term_ready": bool(store.is_ready() or synthetic_open_event), "long_term_ready": False,
    }, cache_context)
    route_decision.update(retrieval_plan)
    source_route = route_decision.get("memory_route") or {}
    short_term_top_k = retrieval_plan["retrieval_plan"]["M_st"]["top_k"]
    route_decision["short_term_policy"] = {
        "enabled": bool(source_route.get("use_short_term")), "top_k": short_term_top_k,
    }
    search_start = time.perf_counter()
    short_term_results = retriever.search(resolved_question, top_k=short_term_top_k, cache_context=cache_context) if store.is_ready() and source_route.get("use_short_term") else []
    if not short_term_results and synthetic_open_event and source_route.get("use_short_term"):
        if overlaps(synthetic_open_event.get("start_time"), synthetic_open_event.get("end_time"), constraint_window(constraints)):
            short_term_results = [synthetic_open_event]
    search_ms = _ms(search_start)
    current_context: dict[str, Any] = {}
    current_selection: dict[str, Any] = {}
    current_results: list[dict[str, Any]] = []
    if current_ready and not current_stale and source_route.get("use_current"):
        current_context = current_store.get_current_context()
        windows = constraint_windows(constraints)
        if windows:
            current_context["frames"] = [
                frame for frame in current_context.get("frames", [])
                if any(overlaps(frame.get("timestamp"), frame.get("timestamp"), window) for window in windows)
            ]
        current_selection = MCurFrameSelector().select_frames_for_query(
            current_context, resolved_question,
            max_images=int(route_decision.get("max_image_evidence") or 0),
            max_frames=int(route_decision.get("evidence_frames_k") or 5),
        )
        if current_selection.get("evidence_frames") or current_context.get("transcript"):
            current_results = [{"current_context": current_context, "current_selection": current_selection}]
    if not short_term_results and current_ready and not current_stale and source_route.get("use_current"):
        current_route = dict(route_decision)
        current_route["query_type"] = route_decision.get("query_type") or "recent_recall"
        current_route["retrieval_mode"] = "current"
        current_route["memory_route"] = dict(current_route.get("memory_route") or {})
        current_route["memory_route"]["use_current"] = True
        current_route["memory_route"]["use_short_term"] = False
        current_route["memory_route"]["use_long_term"] = False
        result = _answer_current_memory(
            session_id=session_id,
            session_dir=session_dir,
            question=question,
            resolved_question=resolved_question,
            route_decision=current_route,
            cache_context=cache_context,
            latency={**latency, "short_term_retrieval_ms": search_ms},
            router_ms=router_ms,
            long_term_ready=False,
            short_term_ready=False,
            cache_used=interaction_enabled,
            cache_hit=bool(cache_context.get("cache_hit") and cache_context.get("is_followup")),
            cache_mode=cache_mode,
            total_start=total_start,
            day_context=day_context,
            stream_handler=stream_handler,
        )
        return _mark_partial_fallback(
            result,
            reason="current_only",
            sources=["M_cur_fallback"],
            warning="answer is based on current frame only because short-term/long-term memory is still building",
        )
    if not short_term_results:
        return {"status": "not_ready", "session_id": session_id, "question": question,
                "message": "No available evidence matches the requested time and enabled memory sources.",
                "query_constraints": constraints, "memory_route": source_route,
                "route_decision": route_decision, "evidence_frames": []}
    partial_diag = _diagnose_partial_memory(
        question=question,
        route_decision=route_decision,
        current_results=current_results,
        short_term_results=short_term_results,
        memory_config={},
        visual_ready=False,
        long_term_ready=False,
    )
    if synthetic_open_event and short_term_results and short_term_results[0].get("synthetic"):
        partial_diag["memory_completeness"] = "provisional_only"
        partial_diag["image_fallback_reasons"] = list(dict.fromkeys(["short_term_provisional", "refined_missing"] + list(partial_diag.get("image_fallback_reasons") or [])))
        partial_diag["image_fallback_reason"] = partial_diag.get("image_fallback_reason") or "short_term_provisional"
    _apply_image_fallback_to_route(route_decision, partial_diag)
    recent_sufficiency = EvidenceSufficiencyEvaluator().evaluate(
        question=question, query_type=str(query_type or ""),
        short_term_results=short_term_results, current_results=current_results,
        explicit_long_term_override=use_long_term is not None,
        query_constraints=route_decision.get("query_constraints"),
    )
    _apply_current_tail_requirement(route_decision, recent_sufficiency, cache_context)
    decision["query_constraints"] = route_decision["query_constraints"]
    memory_results = {"current_results": current_results, "short_term_results": short_term_results}
    fusion_result = MemoryFusion().fuse(
        memory_results=memory_results, memory_decision=decision,
        retrieval_plan=retrieval_plan,
        query_type=str(query_type or "general_qa"), cache_context=cache_context,
    )
    packer = EvidencePacker(session_dir=session_dir)
    pack_start = time.perf_counter()
    pack_result = packer.pack(
        query=question,
        route_decision=route_decision,
        retrieval_result={
            "text_results": [],
            "visual_results": [],
            "fused_results": [],
            "current_results": current_results,
            "current_context": current_context,
            "current_selection": current_selection,
            "evidence_frames": current_selection.get("evidence_frames", []),
            "short_term_results": short_term_results,
            "final_evidence": fusion_result.get("final_evidence", []),
            "fusion_summary": fusion_result.get("fusion_summary", {}),
        },
        cache_context=cache_context,
    )
    pack_ms = _ms(pack_start)
    evidence_frames = pack_result.get("selected_evidence_frames", [])
    selected_image_paths = list(pack_result.get("selected_image_paths_for_mllm") or [])[
        :_effective_total_image_limit(route_decision.get("max_image_evidence"))
    ]
    timestamps = [
        {"start": _safe_float(item.get("start_time")), "end": _safe_float(item.get("end_time"))}
        for item in (pack_result.get("selected_evidence") or short_term_results)
    ]
    local_answer = _build_short_term_answer(question, short_term_results)
    answer = local_answer
    generation_start = time.perf_counter()
    answer_debug: dict[str, Any] = {
        "answer_model": query_model_for("current"),
        "llm_enabled": _env_bool("EM2MEM_MST_ANSWER_WITH_LLM", True),
        "fallback_used": False,
        "local_fallback_answer": local_answer,
    }
    if answer_debug["llm_enabled"]:
        try:
            evidence_budget: dict[str, Any] = {}
            prompt = _build_short_term_llm_prompt(
                resolved_question,
                short_term_results,
                pack_result.get("evidence_pack_summary", {}),
                selected_evidence=pack_result.get("selected_evidence", []),
                evidence_budget=evidence_budget,
            )
            answer_debug["evidence_text_budget"] = evidence_budget
            answer_debug["actual_prompt_text"] = prompt
            if selected_image_paths:
                user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
                for rel_path in selected_image_paths:
                    if (session_dir / rel_path).exists():
                        user_content.append({"type": "text", "text": json.dumps(image_evidence_label(rel_path, pack_result.get("selected_evidence", []), evidence_frames), ensure_ascii=False)})
                        user_content.append({"type": "image", "image": session_dir / rel_path})
                prompt_or_messages: Any = [
                    {
                        "role": "system",
                        "content": (
                            "Answer recent-video questions using only the retrieved micro-events and attached frames. "
                            "Treat provisional captions as uncertain. "
                            f"{_answer_language_instruction()}"
                        ),
                    },
                    {"role": "user", "content": user_content},
                ]
            else:
                prompt_or_messages = prompt
            if callable(stream_handler):
                on_chunk, stream_timing = _make_timed_chunk_handler(stream_handler, stage="answer")
                _emit_stream_event(stream_handler, {"type": "progress", "stage": "generating", "reset_answer": True})
                answer, llm_debug = _llm_stream_with_retries(
                    _get_short_term_answer_model(),
                    prompt_or_messages,
                    _env_int("EM2MEM_MST_ANSWER_RETRIES", 3, "EM2MEM_QUERY_ANSWER_RETRIES"),
                    on_chunk=on_chunk,
                )
                llm_debug["stream_timing"] = stream_timing
            else:
                answer, llm_debug = _llm_generate_with_retries(
                    _get_short_term_answer_model(),
                    prompt_or_messages,
                    _env_int("EM2MEM_MST_ANSWER_RETRIES", 3, "EM2MEM_QUERY_ANSWER_RETRIES"),
                )
            answer_debug["llm_debug"] = llm_debug
        except Exception as exc:
            answer = local_answer
            answer_debug["fallback_used"] = True
            answer_debug["primary_failure"] = failure_details(exc)
            answer_debug["error_debug"] = f"{type(exc).__name__}: {exc}"
    generation_ms = _ms(generation_start)
    stream_timing = _extract_stream_timing(answer_debug)
    answer_debug["image_paths_used"] = list(selected_image_paths)
    answer_debug["image_labels"] = [image_evidence_label(path, pack_result.get("selected_evidence", []), evidence_frames) for path in selected_image_paths]
    result = {
        "status": "ok",
        "session_id": session_id,
        "question": question,
        "resolved_question": resolved_question,
        "query_type": query_type,
        "route_decision": route_decision,
        "memory_route": route_decision.get("memory_route", {}),
        "retrieval_mode": "short_term_only",
        "retrieval_mode_source": route_decision.get("retrieval_mode_source"),
        "long_term_ready": False,
        "short_term_ready": bool(store.is_ready() or synthetic_open_event),
        "short_term_only": not bool(current_results),
        "short_term_results": short_term_results,
        "current_ready": current_ready,
        "current_stale": current_stale,
        "current_used": bool(current_results),
        "recent_recall_sufficiency": recent_sufficiency,
        "visual_embedding_ready": False,
        "visual_fallback": True,
        "use_image_evidence": bool(route_decision.get("use_image_evidence")),
        "use_image_evidence_source": route_decision.get("use_image_evidence_source"),
        "max_image_evidence": int(route_decision.get("max_image_evidence") or 0),
        "sent_image_count": len(selected_image_paths),
        "memory_completeness": partial_diag.get("memory_completeness"),
        "used_image_fallback": bool(selected_image_paths),
        "image_fallback_reason": partial_diag.get("image_fallback_reason"),
        "image_fallback_reasons": partial_diag.get("image_fallback_reasons", []),
        "attached_image_count": len(selected_image_paths),
        "provisional_event_count": partial_diag.get("provisional_event_count", 0),
        "answer": answer,
        "timestamps": timestamps,
        "evidence_frames": evidence_frames,
        "retrieved_memories": [],
        "supporting_semantic_facts": [],
        "text_results": [],
        "visual_results": [],
        "fused_results": [],
        "evidence_pack_summary": pack_result.get("evidence_pack_summary", {}),
        "cache_used": interaction_enabled,
        "cache_hit": bool(cache_context.get("cache_hit") and cache_context.get("is_followup")),
        "cache_mode": cache_mode,
        "cache_context": cache_context,
        "warnings": [
            (
                "short-term event is still open; using provisional frame-stream evidence"
                if synthetic_open_event and short_term_results and short_term_results[0].get("synthetic")
                else "long-term memory is not ready; answering from available current/short-term memory"
            )
        ],
        "latency": {
            **latency,
            "router_ms": router_ms,
            "short_term_retrieval_ms": search_ms,
            "evidence_pack_ms": pack_ms,
            "generation_ms": generation_ms,
            "total_ms": _ms(total_start),
            **({
                "stream_model_first_token_ms": stream_timing.get("stream_first_token_ms"),
                "stream_model_first_token_at": stream_timing.get("stream_first_token_at"),
                "stream_chunk_count": stream_timing.get("stream_chunk_count"),
                "stream_text_chars": stream_timing.get("stream_text_chars"),
            } if stream_timing else {}),
        },
        "raw": {
            "route_decision": route_decision,
            "cache_context": cache_context,
            "mst_state": store.get_state(),
            "current_context": current_context,
            "current_selection": current_selection,
            "fusion_summary": fusion_result.get("fusion_summary", {}),
            "evidence_pack_summary": pack_result.get("evidence_pack_summary", {}),
            "answer_debug": answer_debug,
            "image_paths_used": selected_image_paths,
            "image_selection_summary": pack_result.get("image_selection_summary", {}),
            "selected_evidence": pack_result.get("selected_evidence", []),
            "partial_memory_diagnostics": {**partial_diag, "attached_image_count": len(selected_image_paths)},
        },
    }
    _emit_stream_event(
        stream_handler,
        {
            "type": "final",
            "stage": "complete",
            "text": answer,
            "answer": answer,
            "raw": result.get("raw", {}),
            "latency": result.get("latency", {}),
        },
    )
    if synthetic_open_event and short_term_results and short_term_results[0].get("synthetic"):
        _mark_partial_fallback(
            result,
            reason="short_term_provisional",
            sources=["M_st_open_event"],
            warning="short-term event is still open; using provisional frame-stream evidence",
        )
    elif short_term_results:
        _mark_partial_fallback(
            result,
            reason="long_term_missing",
            sources=["M_st_partial"],
            warning="long-term memory is still building; using short-term fallback",
        )
    return _finalize_cache_result(
        result, question=question, resolved_question=resolved_question,
        cache_mode=cache_mode, interaction_enabled=interaction_enabled,
        cache_write_enabled=cache_write_enabled, cache_context=cache_context,
        interaction_cache=interaction_cache,
    )


def query_session(
    session_id: str,
    question: str,
    sessions_root: Path = storage_settings.sessions_root(),
    top_k: int = 5,
    no_cache: bool = False,
    cache: Any = None,
    output_json: Path | None = None,
    use_image_evidence: Any = "auto",
    max_image_frames: int = 3,
    retrieval_mode: str = "auto",
    max_image_evidence: int | None = 9,
    text_top_k: int | None = None,
    visual_top_k: int | None = None,
    final_evidence_k: int | None = None,
    use_interaction_cache: bool = True,
    cache_mode: str = "auto",
    memory_mode: str = "auto",
    use_current: bool | None = None,
    use_short_term: bool | None = None,
    use_long_term: bool | None = None,
    debug_router: bool = False,
    long_term_retrieval_scheme: str | None = None,
    stream_handler: Any = None,
) -> dict[str, Any]:
    from .query_cache import GLOBAL_SESSION_ENGINE_CACHE

    total_start = time.perf_counter()
    eval_trace = _new_eval_trace()
    query_context = resolve_query_session_context(session_id, sessions_root)
    requested_session_id = session_id
    realtime_session_id = str(query_context.get("realtime_session_id") or session_id)
    short_term_session_id = str(query_context.get("short_term_session_id") or realtime_session_id)
    interaction_cache_session_id = str(query_context.get("interaction_cache_session_id") or realtime_session_id)
    long_term_selection = resolve_query_long_term_candidates(
        session_id,
        sessions_root,
        question=question,
        query_context=query_context,
    )
    long_term_session_id = str(long_term_selection.get("selected_session_id") or query_context.get("long_term_session_id") or session_id)
    query_context["active_long_term_session_id"] = long_term_session_id
    query_context["long_term_selection"] = long_term_selection
    session_dir = sessions_root / realtime_session_id
    short_term_session_dir = sessions_root / short_term_session_id
    long_term_session_dir = sessions_root / long_term_session_id
    long_term_retrieval_scheme = normalize_long_term_retrieval_scheme(long_term_retrieval_scheme)
    normalized_cache_mode, interaction_enabled, _, cache_write_enabled = _interaction_cache_policy(use_interaction_cache, cache_mode)
    request_constraints: dict[str, Any] | None = None

    def _request_scope(state: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal request_constraints
        # A loaded engine can use ST/LT timing when no current stream exists.
        # Do not freeze an unobserved default current clock at zero here.
        if request_constraints is None and state.get("mcur_ready"):
            request_constraints = resolve_query_constraints(question, latest=observed_query_time(state))
        return request_constraints

    def _finalize_stream_result(result: dict[str, Any]) -> dict[str, Any]:
        if "cache_update" not in result:
            # Direct-current answers deliberately skip cache retrieval, but a
            # successful observed turn still needs to be referable next time.
            store = (InteractionCache(session_id=interaction_cache_session_id, session_dir=sessions_root / interaction_cache_session_id)
                     if cache_write_enabled and result.get("status") == "ok" else None)
            _finalize_cache_result(
                result, question=question, resolved_question=result.get("resolved_question") or question,
                cache_mode=normalized_cache_mode, interaction_enabled=interaction_enabled,
                cache_write_enabled=cache_write_enabled, cache_context=result.get("cache_context") or {},
                interaction_cache=store,
            )
        result = mark_answer_failure(result)
        result = _finalize_eval_trace(result, eval_trace)
        result["session_id"] = requested_session_id
        result["query_session_context"] = query_context
        result["day_context"] = query_context.get("day_context") or ({
            "enabled": True,
            "mode": "single_session",
            "day_label": query_context.get("day_label"),
            "day_index": query_context.get("day_index"),
            "weekday_label": query_context.get("weekday_label"),
            "weekday_label_en": query_context.get("weekday_label_en"),
            "display_day_label": query_context.get("display_day_label"),
            "run_id": query_context.get("run_id"),
            "relative_ts_base_ms": query_context.get("relative_ts_base_ms"),
        } if query_context.get("day_label") else None)
        result["long_term_retrieval_scheme"] = long_term_retrieval_scheme
        raw = result.setdefault("raw", {})
        raw["long_term_retrieval_scheme"] = long_term_retrieval_scheme
        raw["query_session_context"] = query_context
        raw["long_term_selection"] = long_term_selection
        try:
            return _attach_stream_query_awareness(
                result,
                session_id=requested_session_id,
                session_dir=session_dir,
                sessions_root=sessions_root,
                project_root=Path(sessions_root).resolve().parent,
                question=question,
            )
        except Exception as exc:
            result.setdefault("stream_context_error", str(exc))
            return result

    if _wants_current_fast_path(
        question,
        retrieval_mode=retrieval_mode,
        memory_mode=memory_mode,
        use_current=use_current,
        use_short_term=use_short_term,
        use_long_term=use_long_term,
    ):
        current_store = MCurStore(session_dir)
        current_state = current_store.get_state()
        current_ready = _is_current_memory_ready(current_store, current_state)
        current_stale = current_store.is_stale(current_state)
        if current_ready and not current_stale:
            short_term_ready = MSTStore(session_dir).is_ready()
            fast_route_decision = QueryRouter().route(
                question,
                request_options={
                    "retrieval_mode": "current",
                    "use_image_evidence": use_image_evidence,
                    "max_image_evidence": min(
                        int(max_image_evidence) if max_image_evidence is not None else _env_int("EM2MEM_MCUR_MAX_QUERY_IMAGES", 3),
                        _env_int("EM2MEM_MCUR_MAX_QUERY_IMAGES", 3),
                    ),
                    "top_k": top_k,
                    "text_top_k": text_top_k,
                    "visual_top_k": visual_top_k,
                    "final_evidence_k": final_evidence_k,
                    "use_current": True,
                    "use_short_term": False,
                    "use_long_term": False,
                    "use_interaction_cache": False,
                    "long_term_retrieval_scheme": long_term_retrieval_scheme,
                },
                session_context={
                    "visual_ready": False,
                    "short_term_ready": short_term_ready,
                    "current_ready": current_ready,
                    "current_stale": current_stale,
                    "long_term_ready": False,
                    "session_id": requested_session_id,
                },
                cache_context={},
                query_constraints=_request_scope(current_state),
            )
            fast_route_decision["retrieval_mode_source"] = "current_fast_path"
            fast_route_decision["fast_path"] = "M_cur_direct"
            result = _answer_current_memory(
                session_id=requested_session_id,
                session_dir=session_dir,
                question=question,
                resolved_question=question,
                route_decision=fast_route_decision,
                cache_context={"cache_hit": False, "is_followup": False, "confidence": 0.0, "reason": "current fast path skips cache retrieval; successful turns may still be written"},
                latency={"cache_lookup_ms": 0, "cache_hit": False, "engine_load_ms": 0, "fast_path": "M_cur_direct"},
                router_ms=0,
                long_term_ready=query_memory_ready(long_term_session_dir),
                short_term_ready=short_term_ready,
                cache_used=False,
                cache_hit=False,
                cache_mode="off",
                total_start=total_start,
                day_context=query_context if query_context.get("day_label") else None,
                stream_handler=stream_handler,
            )
            result["fast_path"] = "M_cur_direct"
            result = _finalize_stream_result(result)
            if output_json:
                write_json(output_json, result)
            return result

    if not query_memory_ready(long_term_session_dir):
        current_store = MCurStore(session_dir)
        store = MSTStore(short_term_session_dir)
        current_state = current_store.get_state()
        current_ready = _is_current_memory_ready(current_store, current_state)
        current_stale = current_store.is_stale(current_state)
        if _is_memory_status_question(question) and session_dir.exists():
            result = _answer_memory_status_question(requested_session_id, session_dir, question, total_start=total_start)
            result = _finalize_stream_result(result)
            if output_json:
                write_json(output_json, result)
            return result
        route_decision = QueryRouter().route(
            question,
            request_options={
                "retrieval_mode": retrieval_mode,
                "use_image_evidence": use_image_evidence,
                "max_image_evidence": max_image_evidence,
                "top_k": top_k,
                "text_top_k": text_top_k,
                "visual_top_k": visual_top_k,
                "final_evidence_k": final_evidence_k,
                "use_current": use_current,
                "use_short_term": use_short_term,
                "use_long_term": use_long_term,
                "use_interaction_cache": use_interaction_cache,
                "long_term_retrieval_scheme": long_term_retrieval_scheme,
            },
            session_context={
                "visual_ready": False,
                "short_term_ready": store.is_ready(),
                "current_ready": current_ready,
                "current_stale": current_stale,
                "long_term_ready": False,
                "session_id": requested_session_id,
            },
            cache_context={},
            query_constraints=_request_scope(current_state),
        )
        if use_current is not False and route_decision.get("retrieval_mode") == "current" and current_ready and not current_stale:
            result = _answer_current_memory(
                session_id=requested_session_id,
                session_dir=session_dir,
                question=question,
                resolved_question=question,
                route_decision=route_decision,
                cache_context={},
                latency={"cache_lookup_ms": 0, "cache_hit": False, "engine_load_ms": 0},
                router_ms=0,
                long_term_ready=False,
                short_term_ready=store.is_ready(),
                cache_used=False,
                cache_hit=False,
                cache_mode="off",
                total_start=total_start,
                day_context=query_context if query_context.get("day_label") else None,
                stream_handler=stream_handler,
            )
            result["short_term_only"] = False
            result = _mark_partial_fallback(
                result,
                reason="current_only",
                sources=["M_cur_fallback"],
                warning="answer is based on current frame only because long-term memory is still building",
            )
            result = _finalize_stream_result(result)
            if output_json:
                write_json(output_json, result)
            return result
        if store.is_ready():
            result = _query_short_term_only(
                session_id=short_term_session_id,
                question=question,
                sessions_root=sessions_root,
                top_k=top_k,
                latency={"cache_lookup_ms": 0, "cache_hit": False, "engine_load_ms": 0},
                retrieval_mode=retrieval_mode,
                use_image_evidence=use_image_evidence,
                max_image_evidence=max_image_evidence,
                text_top_k=text_top_k,
                visual_top_k=visual_top_k,
                final_evidence_k=final_evidence_k,
                use_interaction_cache=use_interaction_cache,
                cache_mode=cache_mode,
                use_current=use_current,
                use_short_term=use_short_term,
                use_long_term=use_long_term,
                debug_router=debug_router,
                long_term_retrieval_scheme=long_term_retrieval_scheme,
                total_start=total_start,
                day_context=query_context if query_context.get("day_label") else None,
                stream_handler=stream_handler,
                query_constraints=request_constraints,
            )
            result = _finalize_stream_result(result)
            if output_json:
                write_json(output_json, result)
            return result
        if _frame_open_event_synthetic_evidence(session_dir) or (current_ready and not current_stale):
            result = _query_short_term_only(
                session_id=short_term_session_id,
                question=question,
                sessions_root=sessions_root,
                top_k=top_k,
                latency={"cache_lookup_ms": 0, "cache_hit": False, "engine_load_ms": 0},
                retrieval_mode=retrieval_mode,
                use_image_evidence=use_image_evidence,
                max_image_evidence=max_image_evidence,
                text_top_k=text_top_k,
                visual_top_k=visual_top_k,
                final_evidence_k=final_evidence_k,
                use_interaction_cache=use_interaction_cache,
                cache_mode=cache_mode,
                use_current=use_current,
                use_short_term=use_short_term,
                use_long_term=use_long_term,
                debug_router=debug_router,
                long_term_retrieval_scheme=long_term_retrieval_scheme,
                total_start=total_start,
                day_context=query_context if query_context.get("day_label") else None,
                stream_handler=stream_handler,
                query_constraints=request_constraints,
            )
            result = _mark_partial_fallback(
                result,
                reason="fallback_memory_available",
                sources=result.get("used_memory_sources") or ["M_st_open_event" if _frame_open_event_synthetic_evidence(session_dir) else "M_cur_fallback"],
                warning="long-term memory is still building; using available current/short-term fallback",
            )
            result = _finalize_stream_result(result)
            if output_json:
                write_json(output_json, result)
            return result
        output = _status_not_ready(session_dir)
        output["session_id"] = requested_session_id
        output["short_term_ready"] = False
        output["current_ready"] = current_ready
        output["current_stale"] = current_stale
        output["long_term_ready"] = False
        output = _finalize_stream_result(output)
        if output_json:
            write_json(output_json, output)
        return output

    current_store = MCurStore(session_dir)
    current_state = current_store.get_state()
    current_ready = _is_current_memory_ready(current_store, current_state)
    current_stale = current_store.is_stale(current_state)
    short_term_ready = MSTStore(short_term_session_dir).is_ready()
    if _is_memory_status_question(question) and session_dir.exists():
        result = _answer_memory_status_question(requested_session_id, session_dir, question, total_start=total_start)
        result = _finalize_stream_result(result)
        if output_json:
            write_json(output_json, result)
        return result
    if use_current is not False and current_ready and not current_stale and str(memory_mode or "auto").strip().lower() != "auto":
        direct_cache_mode, interaction_enabled, cache_read_enabled, cache_write_enabled = _interaction_cache_policy(use_interaction_cache, cache_mode)
        interaction_cache = InteractionCache(session_id=interaction_cache_session_id, session_dir=sessions_root / interaction_cache_session_id)
        cache_context: dict[str, Any] = {"cache_hit": False, "is_followup": False, "confidence": 0.0, "reason": "no cache context"}
        resolved_question = question
        if cache_read_enabled:
            try:
                cache_context = CoreferenceResolver().resolve(
                    question, interaction_cache, latest_seconds=observed_query_time(current_state), query_constraints=_request_scope(current_state)
                )
                resolved_question = resolved_search_question(question, cache_context)
            except Exception as exc:
                cache_context = {"cache_hit": False, "is_followup": False, "confidence": 0.0, "reason": f"cache resolver failed: {exc}"}
        cache_context = _normalize_frame_timestamps_in_context(cache_context)
        direct_router_start = time.perf_counter()
        direct_route_decision = QueryRouter().route(
            question,
            request_options={
                "retrieval_mode": retrieval_mode,
                "use_image_evidence": use_image_evidence,
                "max_image_evidence": max_image_evidence,
                "top_k": top_k,
                "text_top_k": text_top_k,
                "visual_top_k": visual_top_k,
                "final_evidence_k": final_evidence_k,
                "use_current": use_current,
                "use_short_term": use_short_term,
                "use_long_term": use_long_term,
                "use_interaction_cache": interaction_enabled,
                "long_term_retrieval_scheme": long_term_retrieval_scheme,
            },
            session_context={
                "visual_ready": False,
                "short_term_ready": short_term_ready,
                "current_ready": current_ready,
                "current_stale": current_stale,
                "long_term_ready": True,
                "session_id": requested_session_id,
            },
            cache_context=cache_context,
            query_constraints=_request_scope(current_state),
        )
        direct_router_ms = _ms(direct_router_start)
        direct_memory_route = direct_route_decision.get("memory_route") or {}
        direct_current_only = (
            bool(direct_memory_route.get("use_current"))
            and not direct_memory_route.get("use_short_term")
            and not direct_memory_route.get("use_long_term")
        )
        if direct_route_decision.get("retrieval_mode") == "current" or direct_current_only:
            result = _answer_current_memory(
                session_id=requested_session_id,
                session_dir=session_dir,
                question=question,
                resolved_question=resolved_question,
                route_decision=direct_route_decision,
                cache_context=cache_context,
                latency={"cache_lookup_ms": 0, "cache_hit": False, "engine_load_ms": 0},
                router_ms=direct_router_ms,
                long_term_ready=True,
                short_term_ready=short_term_ready,
                cache_used=interaction_enabled,
                cache_hit=bool(cache_context.get("cache_hit") and cache_context.get("is_followup")),
                cache_mode=direct_cache_mode,
                total_start=total_start,
                day_context=query_context if query_context.get("day_label") else None,
                stream_handler=stream_handler,
            )
            _finalize_cache_result(
                result, question=question, resolved_question=resolved_question,
                cache_mode=direct_cache_mode, interaction_enabled=interaction_enabled,
                cache_write_enabled=cache_write_enabled, cache_context=cache_context,
                interaction_cache=interaction_cache,
            )
            result = _finalize_stream_result(result)
            if output_json:
                write_json(output_json, result)
            return result

    cache = cache or GLOBAL_SESSION_ENGINE_CACHE
    try:
        if no_cache:
            load_start = time.perf_counter()
            engine = load_query_engine(
                long_term_session_id,
                sessions_root=sessions_root,
                long_term_retrieval_scheme=long_term_retrieval_scheme,
            )
            engine_load_ms = _ms(load_start)
            cache_hit = False
            cache_lookup_ms = 0
        else:
            lookup_start = time.perf_counter()
            engine, cache_hit, engine_load_ms = cache.get_or_load(
                session_id=long_term_session_id,
                acquire=True,
                long_term_retrieval_scheme=long_term_retrieval_scheme,
                loader=lambda sid: load_query_engine(
                    sid,
                    sessions_root=sessions_root,
                    long_term_retrieval_scheme=long_term_retrieval_scheme,
                ),
            )
            cache_lookup_ms = _ms(lookup_start) - engine_load_ms
    except Exception as exc:
        current_store = MCurStore(session_dir)
        current_state = current_store.get_state()
        current_ready = _is_current_memory_ready(current_store, current_state)
        current_stale = current_store.is_stale(current_state)
        store = MSTStore(short_term_session_dir)
        if use_current is not False and current_ready and not current_stale:
            route_decision = QueryRouter().route(
                question,
                request_options={
                    "retrieval_mode": retrieval_mode,
                    "use_image_evidence": use_image_evidence,
                    "max_image_evidence": max_image_evidence,
                    "top_k": top_k,
                    "text_top_k": text_top_k,
                    "visual_top_k": visual_top_k,
                    "final_evidence_k": final_evidence_k,
                    "memory_mode": memory_mode,
                    "use_current": use_current,
                    "use_short_term": use_short_term,
                    "use_long_term": use_long_term,
                    "use_interaction_cache": use_interaction_cache,
                    "long_term_retrieval_scheme": long_term_retrieval_scheme,
                },
                session_context={
                    "visual_ready": False,
                    "short_term_ready": store.is_ready(),
                    "current_ready": current_ready,
                    "current_stale": current_stale,
                    "long_term_ready": False,
                    "session_id": requested_session_id,
                },
                cache_context={},
                query_constraints=_request_scope(current_state),
            )
            route_memory = route_decision.get("memory_route") or {}
            route_current_only = (
                bool(route_memory.get("use_current"))
                and not route_memory.get("use_short_term")
                and not route_memory.get("use_long_term")
            )
            if route_decision.get("retrieval_mode") == "current" or route_current_only:
                result = _answer_current_memory(
                    session_id=requested_session_id,
                    session_dir=session_dir,
                    question=question,
                    resolved_question=question,
                    route_decision=route_decision,
                    cache_context={},
                    latency={"cache_lookup_ms": 0, "cache_hit": False, "engine_load_ms": 0, "load_error": str(exc)},
                    router_ms=0,
                    long_term_ready=False,
                    short_term_ready=store.is_ready(),
                    cache_used=False,
                    cache_hit=False,
                    cache_mode="off",
                    total_start=total_start,
                    day_context=query_context if query_context.get("day_label") else None,
                    stream_handler=stream_handler,
                )
                result.setdefault("warnings", []).append(f"long-term snapshot load failed; using current fallback: {exc}")
                result["long_term_available"] = False
                result["fallback_reason"] = "no loadable ready long-term snapshot"
                result.setdefault("raw", {})["long_term_load_error"] = str(exc)
                result = _mark_partial_fallback(
                    result,
                    reason="current_only",
                    sources=["M_cur_fallback"],
                    warning="answer is based on current frame only because long-term memory is unavailable",
                )
                result = _finalize_stream_result(result)
                if output_json:
                    write_json(output_json, result)
                return result
        if store.is_ready() or _frame_open_event_synthetic_evidence(session_dir) or (current_ready and not current_stale):
            result = _query_short_term_only(
                session_id=short_term_session_id,
                question=question,
                sessions_root=sessions_root,
                top_k=top_k,
                latency={
                    "cache_lookup_ms": 0,
                    "cache_hit": False,
                    "engine_load_ms": 0,
                    "load_error": str(exc),
                },
                retrieval_mode=retrieval_mode,
                use_image_evidence=use_image_evidence,
                max_image_evidence=max_image_evidence,
                text_top_k=text_top_k,
                visual_top_k=visual_top_k,
                final_evidence_k=final_evidence_k,
                use_interaction_cache=use_interaction_cache,
                cache_mode=cache_mode,
                memory_mode=memory_mode,
                use_current=use_current,
                use_short_term=use_short_term,
                use_long_term=use_long_term,
                debug_router=debug_router,
                long_term_retrieval_scheme=long_term_retrieval_scheme,
                total_start=total_start,
                stream_handler=stream_handler,
                query_constraints=request_constraints,
            )
            result.setdefault("warnings", []).append(f"long-term snapshot load failed; using current/short-term fallback: {exc}")
            result["long_term_available"] = False
            result["fallback_reason"] = "no loadable ready long-term snapshot"
            result.setdefault("raw", {})["long_term_load_error"] = str(exc)
            result = _finalize_stream_result(result)
            if output_json:
                write_json(output_json, result)
            return result
        output = _status_not_ready(session_dir)
        output.update(
            {
                "session_id": requested_session_id,
                "long_term_ready": False,
                "long_term_available": False,
                "fallback_reason": "no loadable ready long-term snapshot",
                "load_error": str(exc),
            }
        )
        output = _finalize_stream_result(output)
        if output_json:
            write_json(output_json, output)
        return output

    try:
        with engine.runtime_session_context(
            realtime_session_id=realtime_session_id,
            short_term_session_id=short_term_session_id,
            interaction_cache_session_id=interaction_cache_session_id,
            requested_session_id=requested_session_id,
            day_context=query_context if query_context.get("day_label") else None,
        ):
            result = engine.query(
                question=question,
                top_k=top_k,
                use_image_evidence=use_image_evidence,
                max_image_frames=max_image_frames,
                retrieval_mode=retrieval_mode,
                max_image_evidence=max_image_evidence,
                text_top_k=text_top_k,
                visual_top_k=visual_top_k or 8,
                final_evidence_k=final_evidence_k,
                use_interaction_cache=use_interaction_cache,
                cache_mode=cache_mode,
                memory_mode=memory_mode,
                use_current=use_current,
                use_short_term=use_short_term,
                use_long_term=use_long_term,
                debug_router=debug_router,
                latency={
                    "cache_lookup_ms": max(0, cache_lookup_ms),
                    "cache_hit": cache_hit,
                    "engine_load_ms": engine_load_ms,
                },
                stream_handler=stream_handler,
                eval_trace=eval_trace,
                query_constraints=request_constraints,
            )
        result["latency"]["total_ms"] = _ms(total_start)
        result["long_term_retrieval_scheme"] = engine.long_term_retrieval_scheme
        result.setdefault("raw", {})["long_term_retrieval_scheme"] = engine.long_term_retrieval_scheme
        result["active_query_memory_version"] = engine.active_query_memory_version
        result["latest_ready_memory_version"] = engine.latest_ready_memory_version
        result["building_memory_version"] = engine.building_memory_version
        result.setdefault("memory_component_versions", engine._memory_component_versions())
        result["using_stale_while_building"] = bool(
            engine.building_memory_version
            and engine.active_query_memory_version
            and int(engine.building_memory_version) > int(engine.active_query_memory_version)
        )
        result = _finalize_stream_result(result)
        if output_json:
            write_json(output_json, result)
        return result
    finally:
        if no_cache:
            engine.close()
        else:
            cache.release(engine)
