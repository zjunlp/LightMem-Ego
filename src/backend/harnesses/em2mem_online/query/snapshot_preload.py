"""Keep one session's query engine near the latest complete memory snapshot."""
import json
import logging
import time
from threading import Event, Thread

from ..model_context import query_model

logger = logging.getLogger(__name__)


class SnapshotPreloader:
    """One reader per active stream. No backlog of stale versions or queued questions."""

    def __init__(self, directory, profile, *, report=None, interval=1.0):
        from em2mem.embedding.snapshot_vectors import SnapshotVectors

        self.vectors = SnapshotVectors()
        self.directory = directory
        self.profile = profile
        self.cache = profile.engine_cache
        self.report = report
        self.interval = interval
        self._stop = Event()
        self._thread = Thread(target=self._watch, name="snapshot-preload", daemon=True)
        self._last_path = None
        self._last_stat = None

    def start(self):
        self._thread.start()
        return self

    def close(self, *, drain=False):
        self._stop.set()
        self._thread.join()
        if drain:
            self.refresh()

    def _watch(self):
        while not self._stop.wait(self.interval):
            self.refresh()

    def refresh(self):
        config = self.directory / "em2mem" / "memory_config.json"
        try:
            stat = config.stat()
            identity = (stat.st_ino, stat.st_mtime_ns, stat.st_size)
            if identity == self._last_stat:
                return
            data = json.loads(config.read_text())
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        path = data.get("latest_snapshot_path")
        lag = data.get("lag") or {}
        if not isinstance(lag, dict):
            return
        if (not path or path == self._last_path or data.get("status") != "memory_ready"
                or lag.get("semantic_lagging") or lag.get("graph_lagging")):
            return
        # Do not retry a failed speculative load on every tick. Normal queries
        # can always fall back to their standard, version-checked loader.
        self._last_stat = identity
        started = time.perf_counter()
        token = query_model.set(self.profile)
        try:
            from .query_engine import load_query_engine
            from .frame_index import warm_frame_index

            with self.cache.borrow(self.directory.name, lambda sid: load_query_engine(
                    sid, sessions_root=self.directory.parent, preload_frames=True, snapshot_vectors=self.vectors)) as (engine, hit, _):
                self._last_path = engine.memory_config.get("latest_snapshot_path")
                version = engine.active_query_memory_version
                if hit:
                    warm_frame_index(engine)
            status = "cached" if hit else "loaded"
        except Exception as error:
            version = data.get("latest_snapshot_version")
            status = type(error).__name__
            logger.warning("Snapshot preload failed (%s), normal query loading remains enabled", status)
        finally:
            query_model.reset(token)
        if self.report:
            self.report(status, version, time.perf_counter() - started)
