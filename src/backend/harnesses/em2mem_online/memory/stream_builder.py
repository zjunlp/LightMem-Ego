"""In-process consumer for an ordered stream of closed micro-events."""
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from time import perf_counter

from .build_policy import visual_gap
from .incremental import IncrementalMemoryAppender
from .short_term import MSTStore
from .short_term.micro_event_refiner import MicroEventRefiner
from .short_term.mst_to_episodic import build_episodic_from_mst


class StreamingMemoryBuilder:
    """Overlap model calls across windows. Only the publisher advances snapshots."""

    def __init__(self, directory, model, *, workers=4, transcribe=None, report=None, realtime=False, excluded_intervals=()):
        self.excluded_intervals = excluded_intervals
        self.realtime = realtime
        self.failure = None
        self.directory = directory
        self.store = MSTStore(directory)
        self.model = model
        self.transcribe = transcribe
        self.report = report or (lambda *args: None)
        self.refiners = ThreadPoolExecutor(workers, thread_name_prefix="event")
        self.windows = ThreadPoolExecutor(2, thread_name_prefix="episode")
        self.publisher = ThreadPoolExecutor(1, thread_name_prefix="snapshot")
        self.capacity = BoundedSemaphore(workers * 2)
        self.pending = []
        self.publications = []
        self.start = 0
        self.last = 0

    def _refine(self, source):
        started = perf_counter()
        event = dict(source)
        if self.transcribe:
            segments = self.transcribe(event)
            event.update(transcript_segments=segments, transcript=" ".join(s["text"] for s in segments))
            self.report("asr", event["end_time"], perf_counter() - started)
        started = perf_counter()
        blocked = any(event["start_time"] < end and event["end_time"] > start
                      for start, end in self.excluded_intervals)
        if not blocked:
            refiner = MicroEventRefiner(backend="openai", model=self.model, compact=self.realtime)
            for _ in range(2):
                refined = refiner.refine_event(event, self.directory)
                if refined["status"] == "refined":
                    break
                if refined["refine"].get("media_rejected"):
                    blocked = True
                    break
            else:
                raise RuntimeError(f"Refinement failed for {event['event_id']}")
        if blocked:
            # Never attach rejected frames to subsequent model calls.
            refined = visual_gap(event)
            self.report("visual_gap", event["end_time"], perf_counter() - started)
        with self.store.mutation_lock():
            current, = self.store.archive_by_ids([event["event_id"]])
            if any(current.get(k) != source.get(k) for k in ("version", "transcript_version", "updated_at")):
                raise RuntimeError(f"Concurrent update for {event['event_id']}")
            self.store.update_events([refined])
        if not blocked:
            self.report("refined", event["end_time"], perf_counter() - started)

    def submit(self, events):
        for event in events:
            end = event["end_time"]
            if end <= event["start_time"]:
                continue
            if event["start_time"] < self.last:
                raise ValueError("Expected non-overlapping closed frame events")
            self.capacity.acquire()
            task = self.refiners.submit(self._refine, event)
            task.add_done_callback(lambda _: self.capacity.release())
            self.pending.append((end, task))
            self.last = end
            while self.start + 30 <= end:
                self._schedule(self.start + 30, False)

    def _schedule(self, end, tail):
        tasks = [task for _, task in self.pending]
        self.pending = [(stop, task) for stop, task in self.pending if stop > end]
        episode = self.windows.submit(self._episode, self.start, end, tasks, tail)
        self.publications.append(self.publisher.submit(self._publish, end, episode, tail))
        self.start = end
        if len(self.publications) >= 4:
            self.publications.pop(0).result()

    def _episode(self, start, end, tasks, tail):
        for task in tasks:
            task.result()
        started = perf_counter()
        result = build_episodic_from_mst(session_id=self.directory.name, sessions_root=self.directory.parent,
                                         backend="rule" if self.realtime else "openai",
                                         window_start=start, window_end=end, seal_tail=tail)
        if result["generated_episode_count"] != 1:
            raise RuntimeError(f"Episode {start}-{end} not ready: {result['skipped_windows']}")
        self.report("episode", end, perf_counter() - started)
        return result["generated_episode_ids"]

    def _publish(self, end, episode, tail):
        if self.failure:
            raise RuntimeError("Earlier snapshot failed") from self.failure
        try:
            self._commit(end, episode.result(), tail)
        except Exception as exc:
            self.failure = exc
            raise

    def _commit(self, end, ids, tail):
        started = perf_counter()
        writer = IncrementalMemoryAppender(session_id=self.directory.name, sessions_root=self.directory.parent,
                                           project_root=self.directory.parent.parent, model_name=self.model,
                                           flush_scales=tail, structured_only=self.realtime)
        result = writer.append_ready_episodes(episode_ids=ids)
        if result.graph_lagging or result.semantic_lagging or result.appended_episode_ids != ids:
            raise RuntimeError(f"Incomplete snapshot for {ids}")
        self.report("published", end, perf_counter() - started)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        try:
            if exc_type is None:
                if self.pending:
                    self._schedule(self.last, True)
                for task in self.publications:
                    task.result()
        finally:
            for pool in (self.refiners, self.windows, self.publisher):
                pool.shutdown(wait=True, cancel_futures=exc_type is not None)
