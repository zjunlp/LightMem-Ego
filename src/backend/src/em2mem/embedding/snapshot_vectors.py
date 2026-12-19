"""A stream-local working set of immutable, content-addressed vector rows."""
from collections import OrderedDict
from threading import Lock

import numpy as np


class SnapshotVectors:
    """Only the preloader owns this cache. Paths include model identity and text hash."""

    def __init__(self, budget=32 << 20):
        self._rows = OrderedDict()
        self._budget = budget
        self._bytes = 0
        self._lock = Lock()
        self.hits = 0

    def get(self, path):
        with self._lock:
            row = self._rows.get(path)
            if row is not None:
                self.hits += 1
                self._rows.move_to_end(path)
            return row

    def remember(self, path, vector):
        if vector.nbytes > self._budget:
            return
        with self._lock:
            if path in self._rows:
                return
            # Do not pin the full batch through a view into the model output.
            row = vector.copy()
            row.flags.writeable = False
            self._rows[path] = row
            self._bytes += row.nbytes
            while self._bytes > self._budget:
                self._bytes -= self._rows.popitem(last=False)[1].nbytes


def read_vector(path, dimension, hot):
    if hot is not None:
        row = hot.get(path)
        if row is not None:
            return row
    row = np.load(path, allow_pickle=False)
    if (row.ndim != 1 or not row.size or (dimension and row.size != dimension)
            or not np.isfinite(row).all()):
        raise ValueError("Invalid cached vector")
    if hot is not None:
        hot.remember(path, row)
    return row
