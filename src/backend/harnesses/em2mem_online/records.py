"""Translate current, short-term and versioned long-term memory into application records."""
from contracts.errors import HarnessError
from contracts.memory import MemoryRecord
from harnesses.em2mem_online.memory.view.service import LongTermMemoryViewService, MemoryViewError
from harnesses.em2mem_online.query.interaction_cache import clear_interaction_cache
from harnesses.em2mem_online.memory.short_term.schemas import effective_caption


class OnlineRecords:
    def __init__(self, pipeline):
        self.pipeline = pipeline
        self.sid = pipeline.sid
        self.view = LongTermMemoryViewService(pipeline.directory.parent, self.sid)

    def _short(self, item):
        caption = item.get("event_caption_refined") or item.get("refined_caption") or item.get("caption")
        text = caption or item.get("transcript") or effective_caption(item)[0]
        frame = (item.get("keyframes") or [{}])[0]
        return MemoryRecord(
            item["event_id"], self.sid, "M_st", text,
            timestamp_ns=int(float(item.get("end_time") or 0) * 1e9),
            stream_id=item.get("stream_id", ""), payload_ref=frame.get("path", "") if isinstance(frame, dict) else "",
            version=int(item.get("version") or 1), editable=not item.get("merged_to_long_term"),
            metadata={k: item.get(k) for k in ("start_time", "end_time", "status", "transcript")})

    def _long(self):
        try:
            payload = self.view.load().payload
        except MemoryViewError as exc:
            if exc.code == "memory_not_ready":
                return
            raise HarnessError(exc.code, exc.status_code) from exc
        groups = dict(payload["episodic"], semantic=payload["semantic"], visual=payload["visual"])
        for scale, group in groups.items():
            for item in group:
                yield MemoryRecord(item["id"], self.sid, "M_lt:" + scale, item["content"],
                                   version=payload["memory_version"] or 1, editable=False,
                                   metadata={"scale": scale, "versioned_edit": item.get("editable", False)})

    def records(self, tier=None, *, limit=None):
        if tier in (None, "M_st"):
            events = (self.pipeline.short.load_events() if limit is None
                      else self.pipeline.short.get_recent_events(limit))
            for item in reversed(events):
                yield self._short(item)
        if tier in (None, "M_cur"):
            for frame in reversed(self.pipeline.current.load_frames()):
                yield MemoryRecord(frame.get("frame_id") or frame["path"], self.sid, "M_cur", frame["path"],
                                   timestamp_ns=int(frame["timestamp"] * 1e9), payload_ref=frame["path"], editable=False)
            for segment in reversed(self.pipeline.current.load_transcript_segments()):
                if tier or not segment.get("note_id"):
                    yield MemoryRecord("current_" + str(segment.get("segment_id") or segment["start"]), self.sid,
                                       "M_cur", segment["text"], editable=False,
                                       timestamp_ns=int(segment["end"] * 1e9))
        if not tier or tier.startswith("M_lt"):
            for item in self._long():
                if tier in (None, "M_lt", item.tier):
                    yield item

    def edit(self, mid, content):
        store = self.pipeline.short
        with store.mutation_lock():
            active = store.load_events()
            event = next((e for e in active if e["event_id"] == mid), None)
            if not event:
                return None
            if event.get("merged_to_long_term"):
                raise HarnessError("Edit the versioned long-term record instead.", 409)
            if content is None:
                store.save_archive_events([e for e in store.load_archive_events() if e["event_id"] != mid])
                store.save_events([e for e in active if e["event_id"] != mid])
            else:
                event.update(event_caption_refined=content, version=event["version"] + 1,
                             needs_refine=False, status="refined")
                store.update_events([event])
        if event.get("annotation"):
            self.pipeline.current.edit_note(mid, content)
        clear_interaction_cache(self.pipeline.directory, self.sid)
        return self._short(event)
