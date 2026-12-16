"""Incremental fine-event vectors, prepared outside the question path."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import threading
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from collections import OrderedDict
from pathlib import Path
from typing import Any
from uuid import uuid4

import numpy as np

from config_values import env_int
from harnesses.em2mem_online.preprocess.io_utils import utc_now_iso, write_json_atomic

_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mst-semantic")
_LOCK = threading.RLock()
_PENDING: dict[str, tuple[Any, dict[str, str]]] = {}
_RUNNING: set[str] = set()
_INDEXES = OrderedDict()
_INDEX_LIMIT = max(1, env_int("EM2MEM_MST_INDEX_CACHE_SESSIONS", 8))
_ENCODER = None


def enabled() -> bool:
    default = "1" if os.getenv("EM2MEM_TEXT_EMBED_BACKEND") == "remote" else "0"
    return os.getenv("EM2MEM_MST_SEMANTIC_ENABLED", default).lower() in {"1", "true", "yes", "on"}


def event_text(event: dict[str, Any]) -> str:
    # retrieval_text already repeats the structured fields in newer stores.
    # Encode their substantive values once, without paths/confidence/schema.
    values = [event.get("event_caption_refined") or event.get("retrieval_text")
              or event.get("event_caption_fast"), event.get("transcript")]
    for field in ("visual_objects", "main_actions", "state_changes", "visual_observations"):
        for record in event.get(field) or []:
            if isinstance(record, dict):
                parts = [record.get(key) for key in ("actor", "action", "objects", "entity", "attribute",
                         "before", "after", "name", "attributes", "description") if record.get(key)]
                values.append(" ".join(part if isinstance(part, str) else json.dumps(part, ensure_ascii=False) for part in parts))
    return "\n".join(dict.fromkeys(str(value).strip() for value in values if value and str(value).strip()))


def _encoder():
    global _ENCODER
    with _LOCK:
        if _ENCODER is None:
            import harnesses.em2mem_online.retrieval.text_embedding_runtime as online_text_embedding_runtime  # Sets up the local source path.
            from em2mem.embedding import EmbeddingModel
            _ENCODER = EmbeddingModel()
        return _ENCODER


def _normalized(vectors):
    values = np.asarray(vectors, dtype=np.float32)
    if values.ndim == 1:
        values = values.reshape(1, -1)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Invalid short-term embedding matrix")
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


class ShortTermSemanticIndex:
    def __init__(self, session_dir: Path, encoder=None, *, namespace: str | None = None):
        self.encoder = encoder
        identity = {key: os.getenv(key, "") for key in (
            "EM2MEM_TEXT_EMBED_BACKEND", "EM2MEM_TEXT_EMBED_MODEL", "EM2MEM_TEXT_EMBED_URL",
            "EM2MEM_TEXT_EMBED_NORMALIZE", "EM2MEM_TEXT_EMBED_REVISION")}
        identity["schema"] = "fine-event-v1"
        self.namespace = namespace or hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:20]
        self.root = Path(session_dir) / "short_term" / "semantic_index" / self.namespace
        self.path = self.root / "vectors.npz"
        self.state_path = self.root / "state.json"
        self._read_lock = threading.Lock()
        self._signature = None
        self._vectors: dict[str, np.ndarray] = {}
        self.last_search: dict[str, Any] = {"status": "not_ready"}
        self._prepared_signature = None
        self._prepared_at = 0.0

    def _key(self, event, text=None):
        if text is None:
            text = event_text(event)
        return hashlib.sha256((str(event.get("event_id")) + "\0" + text).encode()).hexdigest()

    def _read(self):
        with self._read_lock:
            return self._read_snapshot()

    def _read_snapshot(self):
        try:
            stat = self.path.stat()
            signature = (stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
            if signature != self._signature:
                with np.load(self.path, allow_pickle=False) as data:
                    if str(data["namespace"].item()) != self.namespace:
                        return {}
                    self._vectors = {str(key): vector for key, vector in zip(data["keys"], data["vectors"])}
                self._signature = signature
            return self._vectors
        except (OSError, ValueError, KeyError, EOFError, zipfile.BadZipFile):
            return {}

    def _write(self, vectors):
        temporary = self.root / f".{uuid4().hex}.npz"
        try:
            with temporary.open("wb") as handle:
                np.savez_compressed(handle, namespace=np.array(self.namespace),
                    keys=np.array(list(vectors)), vectors=np.stack(list(vectors.values())))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, self.path)
            # Readers get immutable generations. A builder may keep inserting
            # into its own dictionary while the next batch is in flight.
            with self._read_lock:
                stat = self.path.stat()
                self._vectors = dict(vectors)
                self._signature = (stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size)
        finally:
            temporary.unlink(missing_ok=True)

    def _documents(self, events):
        docs = {}
        for event in events:
            if not event.get("event_id"):
                continue
            if event.get("event_caption_refined") or event.get("status") in {"refined", "final"}:
                text = event_text(event)
                if text:
                    docs[self._key(event, text)] = text
        return docs

    def build(self, events: list[dict[str, Any]]) -> dict[str, Any]:
        return self._build_documents(self._documents(events))

    def _build_documents(self, docs):
        if not docs:
            return {"status": "empty", "encoded": 0}
        self.root.mkdir(parents=True, exist_ok=True)
        with (self.root / "build.lock").open("a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            vectors = self._read().copy()
            # A prefix-time query or partial retry may supply only a subset.
            # Retain content-addressed vectors outside it: eligibility is checked
            # against the current candidate records, not cache membership.
            missing = [key for key in docs if key not in vectors]
            encoded_count = 0
            batch_size = max(1, env_int("EM2MEM_MST_EMBED_BATCH_SIZE", 2))
            checkpoint = max(1, env_int("EM2MEM_MST_INDEX_CHECKPOINT", 128))
            # Keep the first batch available quickly. Subsequent disk snapshots
            # are independent of the encoder's (often tiny) inference batches.
            published = 0
            for offset in range(0, len(missing), batch_size):
                keys = missing[offset:offset + batch_size]
                encoder = self.encoder or _encoder()
                encoded = _normalized(encoder.encode_text([docs[key] for key in keys], batch_size=batch_size))
                if len(encoded) != len(keys):
                    raise ValueError("Short-term embedding count mismatch")
                vectors.update(zip(keys, encoded))
                encoded_count += len(keys)
                if not published or encoded_count - published >= checkpoint or encoded_count == len(missing):
                    self._write(vectors)
                    published = encoded_count
                    if published < len(missing):
                        write_json_atomic(self.state_path, {
                            "status": "building", "ready": len(docs) - len(missing) + published,
                            "total": len(docs), "updated_at": utc_now_iso(),
                        })
            result = {"status": "ready", "ready": len(docs), "total": len(docs), "cached_versions": len(vectors),
                      "encoded": encoded_count, "updated_at": utc_now_iso()}
            write_json_atomic(self.state_path, result)
            return result

    def prepare(self, events):
        """Coalesce updates without making readers wait for a builder lock."""
        key = str(self.path)
        docs = self._documents(events)
        if not docs:
            return
        signature = tuple(docs)
        with _LOCK:
            if signature == self._prepared_signature and time.monotonic()-self._prepared_at < 30:
                return
            self._prepared_signature, self._prepared_at = signature, time.monotonic()
            _PENDING[key] = (self, docs)
            if key not in _RUNNING:
                _RUNNING.add(key)
                _EXECUTOR.submit(_build_pending, key)

    def scores(self, question: str, events: list[dict[str, Any]]) -> dict[str, float]:
        vectors = self._read()
        available = [(str(event["event_id"]), vector) for event in events
                     if (vector := vectors.get(self._key(event))) is not None]
        self.last_search = {"status": "ready" if len(available) == len(events) else "partial" if available else "not_ready",
                            "indexed_candidates": len(available), "eligible_candidates": len(events)}
        if not available:
            return {}
        try:
            encoder = self.encoder or _encoder()
            query = encoder.encode_query(question) if hasattr(encoder, "encode_query") else encoder.encode_text([question])
            query = _normalized(query)[0]
            identities, rows = zip(*available)
            scores = np.clip(np.stack(rows) @ query, 0.0, 1.0)
            return dict(zip(identities, scores.tolist()))
        except Exception as exc:
            self.last_search.update(status="fallback", error=f"{type(exc).__name__}: {exc}")
            return {}


def _build_pending(key):
    while True:
        with _LOCK:
            item = _PENDING.pop(key, None)
            if item is None:
                _RUNNING.discard(key)
                return
        index, docs = item
        try:
            index._build_documents(docs)
        except Exception as exc:
            index.root.mkdir(parents=True, exist_ok=True)
            write_json_atomic(index.state_path, {"status": "failed", "error": f"{type(exc).__name__}: {exc}",
                                               "updated_at": utc_now_iso()})


def get_index(session_dir: Path, encoder=None):
    candidate = ShortTermSemanticIndex(session_dir, encoder)
    key = str(candidate.path)
    with _LOCK:
        index = _INDEXES.setdefault(key, candidate)
        _INDEXES.move_to_end(key)
        while len(_INDEXES) > _INDEX_LIMIT:
            _INDEXES.popitem(last=False)
        if encoder is not None:
            index.encoder = encoder
        return index


def schedule_semantic_index(session_dir: Path, events):
    if enabled():
        get_index(session_dir).prepare(events)
