"""JSONL event snapshots. All reads and publications run under MSTStore.mutation_lock.

Rows held here are internal and never handed to writers or API consumers. A new
file generation is detected even if a worker reuses the same state version.
"""
import json
import os
from collections import OrderedDict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from threading import Lock
from uuid import uuid4

from config_values import env_int

# Budget is in encoded bytes, excluding decoded Python objects.
_BUDGET = max(0, env_int("EM2MEM_MST_CACHE_BYTES", 32 * 1024 * 1024))
_LOCK = Lock()
_CACHE = OrderedDict()
_cache_bytes = 0


def _generation(path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size


def _encode(row):
    return json.dumps(row, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"


@dataclass(frozen=True, eq=False)
class Snapshot:
    """Each instance identifies a single publication, even when version numbers repeat."""
    rows: tuple
    lines: tuple
    generation: tuple | None

    def copy(self, selection=slice(None)):
        # Decode only requested rows, including independent nested lists/dicts.
        return [json.loads(line) for line in self.lines[selection]]


def _remember(key, snapshot):
    global _cache_bytes
    with _LOCK:
        old = _CACHE.pop(key, None)
        if old:
            _cache_bytes -= old.generation[-1]
        if not snapshot.generation or not 0 < snapshot.generation[-1] <= _BUDGET:
            return
        _CACHE[key] = snapshot
        _cache_bytes += snapshot.generation[-1]
        while _cache_bytes > _BUDGET or len(_CACHE) > 64:
            _, expired = _CACHE.popitem(last=False)
            _cache_bytes -= expired.generation[-1]


class EventFile:
    def __init__(self, path: Path):
        self.path = path
        self.key = path.absolute()

    def read(self, normalize):
        generation = _generation(self.path)
        with _LOCK:
            cached = _CACHE.get(self.key)
            if cached and cached.generation == generation:
                _CACHE.move_to_end(self.key)
                return cached
        if generation is None:
            return Snapshot((), (), None)
        rows, lines = [], []
        with self.path.open(encoding="utf-8", errors="replace") as source:
            for line in source:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(row, dict):
                    event = normalize(row)
                    rows.append(event)
                    lines.append(_encode(event))
        snapshot = Snapshot(tuple(rows), tuple(lines), generation)
        _remember(self.key, snapshot)
        return snapshot

    def publish(self, events, previous=None):
        """Reuse unmodified encodings, retaining atomic replacement and fsync."""
        reused = {} if previous is None else {
            id(row): line for row, line in zip(previous.rows, previous.lines)
        }
        rows, lines = [], []
        for event in events:
            line = reused.get(id(event))
            if line is None:
                line = _encode(event)
                event = json.loads(line)
            rows.append(event)
            lines.append(line)

        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp = self.path.with_name(f".{self.path.name}.{uuid4().hex}.tmp")
        try:
            with temp.open("wb") as handle:
                handle.writelines(lines)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temp, self.path)
        finally:
            temp.unlink(missing_ok=True)
        _remember(self.key, Snapshot(tuple(rows), tuple(lines), _generation(self.path)))


class ArchiveFile(EventFile):
    """A single ordered insert can skip the historical scan and snapshot rewrite.

    Only trust an ID set established by our own successful full publication.
    A restart, concurrent writer, duplicate, late event or retention limit
    takes the regular atomic merge path. Never append behind a damaged tail.
    """
    def __init__(self, path):
        super().__init__(path)
        self._stamp = None
        self._ids = set()

    def publish(self, events, previous=None):
        self._stamp = None
        super().publish(events, previous)
        self._ids = {str(row["event_id"]) for row in events}
        if events and len(self._ids) == len(events):
            self._last = event_order(events[-1])
            self._stamp = _generation(self.path)

    def append_one(self, event, expected_count):
        key = event_order(event)
        if (self._stamp is None or expected_count != len(self._ids) or key <= self._last or key[1] in self._ids
                or _generation(self.path) != self._stamp):
            return False
        line = _encode(event)
        size = self._stamp[-1]
        with _LOCK:
            prior = _CACHE.get(self.key)
        if prior is not None and prior.generation != self._stamp:
            prior = None
        self._stamp = None
        with self.path.open("ab", buffering=0) as handle:
            try:
                if handle.write(line) != len(line):
                    raise OSError("Incomplete event append")
                os.fsync(handle.fileno())
            except BaseException:
                handle.truncate(size)
                os.fsync(handle.fileno())
                raise
        self._last = key
        self._ids.add(key[1])
        self._stamp = _generation(self.path)
        # The next reader should only decode this row. Never alias the caller's
        # mutable event or extend a snapshot from a different file generation.
        if (prior is not None and self._stamp and prior.generation[:2] == self._stamp[:2]
                and self._stamp[-1] == size + len(line) <= _BUDGET):
            _remember(self.key, Snapshot(prior.rows + (json.loads(line),), prior.lines + (line,), self._stamp))
        return True


@lru_cache(maxsize=16)
def archive_file(path: Path):
    # Frame/ASR workers recreate their stores for every observation. The
    # mutation lock and generation checks also protect this shared cursor.
    return ArchiveFile(path)


def event_order(item):
    return float(item.get("start_time", 0.0)), str(item.get("event_id", ""))
