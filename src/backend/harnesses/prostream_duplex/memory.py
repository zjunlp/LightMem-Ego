"""Session-local evidence. Retain selected images in RAM, never in the event log."""

from collections import deque
from dataclasses import dataclass
import re
from uuid import uuid4

from contracts.memory import MemoryRecord
from .protocol import Capture
from .time_refs import time_targets

_FOLLOW_UP = re.compile(
    r"你说|我问|刚[才刚]|刚说|它|他|她|那[个是]|为什么|\b(it|they|that|why|ask|said|you say)\b", re.I
)
_RECALL = re.compile(
    r"早些|之前|刚才|刚刚|上次|最先|最初|一开始|先前|回顾|记得|之前|刚说|earlier|before|previous|remember|recall|first|last time",
    re.I,
)


def terms(text):
    words = re.findall(r"[a-z0-9]+|[\u3400-\u9fff]", text.casefold())
    return set(words) | {a + b for a, b in zip(words, words[1:])}


@dataclass
class Entry:
    record: MemoryRecord
    index: set


class OnlineMemory:
    """Independent budgets for sparse visual anchors and finalized text."""

    def __init__(self, sid, max_bytes=24 << 20, limit=256):
        self.sid = sid
        self.max_bytes = max_bytes
        self.entries = deque(maxlen=limit)
        self.frames = deque()
        self.size = 0
        self.latest = None

    def observe(self, frame):
        self.latest = frame
        if self.frames and frame.t - self.frames[-1].t < 1:
            return
        self.anchor(frame)

    def anchor(self, frame):
        if not frame or len(frame.data) > self.max_bytes:
            return
        if self.frames and self.frames[-1].t >= frame.t:
            # A slow watch turn may finish after a newer capture was admitted.
            if any(f.t == frame.t for f in self.frames):
                return
            i = next(i for i, f in enumerate(self.frames) if f.t > frame.t)
            self.frames.insert(i, frame)
        else:
            self.frames.append(frame)
        self.size += len(frame.data)
        while self.size > self.max_bytes or len(self.frames) > 240:
            self.size -= len(self.frames.popleft().data)

    def note(self, tier, text, t, **metadata):
        row = MemoryRecord(
            uuid4().hex, self.sid, tier, text, editable=False, metadata=dict(metadata, seconds=t)
        )
        self.entries.append(Entry(row, terms(text)))
        return row

    def list(self, tier=None, limit=100):
        return [e.record for e in reversed(self.entries) if not tier or tier == e.record.tier][
            : max(0, limit)
        ]

    def search(self, text, tier=None, limit=8):
        keys = terms(text)
        hits = [
            (len(keys & e.index) / max(1, len(keys | e.index)), e.record)
            for e in reversed(self.entries)
            if not tier or e.record.tier == tier
        ]
        hits.sort(key=lambda x: x[0], reverse=True)
        return [r for score, r in hits if score][: max(0, limit)]

    def history(self, question, t):
        requested = time_targets(question, t)
        frames, records = {}, []
        if requested:
            # A targeted question must not pick up later observations, including
            # the latest image. Limit work even for long lists of timestamps.
            targets = [x for x in requested if 0 <= x <= t]
            for target in targets:
                # Prefer exact visual evidence over a possibly approximate
                # verbal alert. A note about the next event can otherwise be
                # attributed to the wrong frame in a two-time comparison.
                if len(targets) > 1 and (
                    (self.latest and self.latest.t == target) or any(f.t == target for f in self.frames)
                ):
                    continue
                hit = max(
                    (
                        e.record
                        for e in self.entries
                        if e.record.tier == "observation" and 0 <= target - e.record.metadata["seconds"] <= 3
                    ),
                    key=lambda r: r.metadata["seconds"],
                    default=None,
                )
                if hit and hit not in records:
                    records.append(hit)
        else:
            if _RECALL.search(question):
                ranked = self.search(question, "observation", 3)
                recent = self.list("observation", 3)
                records = list(
                    {r.memory_id: r for r in ranked + recent if r.metadata["seconds"] <= t}.values()
                )[:3]
            targets = [r.metadata["seconds"] for r in records]
            if _FOLLOW_UP.search(question):
                records.extend(r for r in self.list("dialogue", 2) if r.metadata["seconds"] <= t)
            if self.latest and self.latest.t <= t:
                frames[self.latest.t] = self.latest
        for target in targets:
            options = (f for f in self.frames if f.t <= target)
            frame = max(options, key=lambda f: f.t, default=None)
            if self.latest and self.latest.t <= target and (not frame or self.latest.t > frame.t):
                frame = self.latest
            if frame and target - frame.t <= 2 and frame.t not in frames:
                frames[frame.t] = Capture(frame.t, frame.data, "HISTORY")
        return [frames[key] for key in sorted(frames)], records

    def clear(self):
        self.frames.clear()
        self.entries.clear()
        self.latest = None
        self.size = 0
