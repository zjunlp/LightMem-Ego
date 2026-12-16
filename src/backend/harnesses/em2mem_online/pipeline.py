"""Disk protocol and worker scheduling shared with the legacy streaming endpoints."""
import hashlib
import os
import time
from pathlib import Path
from uuid import uuid4

from config_values import env_bool
from contracts.errors import HarnessError
from harnesses.em2mem_online.memory.current.mcur_store import MCurStore
from harnesses.em2mem_online.streaming.pipeline.audio_stream import AudioStreamStore
from harnesses.em2mem_online.streaming.pipeline.frame_stream import FrameStreamStore
from harnesses.em2mem_online.streaming.pipeline.realtime_ingest import ingest_audio_chunk, ingest_frame
from harnesses.em2mem_online.preprocess.io_utils import utc_now_iso, write_json_atomic, write_status
from harnesses.em2mem_online.memory.short_term.frame_stream_event_builder import FrameStreamMicroEventBuilder
from harnesses.em2mem_online.memory.short_term.mst_store import MSTStore
from harnesses.em2mem_online.memory.short_term.stream_chunk_manager import StreamChunkManager, probe_duration


class OnlinePipeline:
    def __init__(self, config, *, on_events=None):
        self.on_events = on_events
        if on_events and env_bool("EM2MEM_FRAME_STREAM_ENQUEUE_REFINE", True):
            raise ValueError("Inline event processing requires the disk refine queue to be disabled")
        self.sid = config["session_id"]
        root = Path(config["sessions_root"]).resolve()
        self.directory = root / self.sid
        self.project = root.parent
        self.mode = "chunk" if config.get("transport_id") == "video_chunks" else "frame_audio_stream"
        self.manager = StreamChunkManager(self.directory)
        self.current = MCurStore(self.directory)
        self.short = MSTStore(self.directory)
        self.model = config["model_id"]
        self.origins = {}
        self.last_index = {"image": -1, "audio": -1}

    def start(self):
        self.directory.mkdir(parents=True, exist_ok=False)
        meta = {"harness_id": "em2mem_online", "model_id": self.model, "input_mode": self.mode}
        write_json_atomic(self.directory / "metadata.json", {
            "session_id": self.sid, "source": "stream", "upload_time": utc_now_iso(),
            "saved_video_path": str(self.directory / "input.mp4"), "metadata": meta, **meta,
        })
        state = self.manager.init_stream(
            chunk_duration=float(os.getenv("EM2MEM_STREAM_PROCESSING_CHUNK_SECONDS") or 5), metadata=meta)
        state["input_mode"] = self.mode
        if self.mode == "frame_audio_stream":
            for key, store in (("frame_stream", FrameStreamStore), ("audio_stream", AudioStreamStore)):
                stream = store(self.directory)
                stream.initialize(stream_id=state["stream_id"], input_mode=self.mode)
                state[key] = stream.public_status(input_mode=self.mode)
        self.manager.save_stream_state(state)
        write_status(session_dir=self.directory, session_id=self.sid, status="streaming",
                     stage="stream_active", progress=0, error=None)
        self.started = time.monotonic_ns()

    def stop(self):
        self.manager.mark_stream_ending(final_chunk_index=None, close_open_event=True)
        if self.mode == "frame_audio_stream" and env_bool("EM2MEM_FRAME_STREAM_ENABLE_MST", True):
            closed = FrameStreamMicroEventBuilder(self.directory).close_open_event(
                project_root=self.project, enqueue_refine=env_bool("EM2MEM_FRAME_STREAM_ENQUEUE_REFINE", True),
                reason="stream_end")
            self._notify_events(closed)
        write_status(session_dir=self.directory, session_id=self.sid, status="streaming",
                     stage="stream_ending", progress=0, error=None)
        self.manager.enqueue_stream_end_if_ready(self.project)

    def _notify_events(self, result):
        if self.on_events and result and result.get("closed_event_ids"):
            self.on_events(self.short.archive_by_ids(result["closed_event_ids"]))

    def _video(self, obs):
        path = self.manager.tmp_dir / f"{uuid4().hex}.mp4"
        try:
            path.write_bytes(obs.payload_bytes)
            duration = probe_duration(path)
            result = self.manager.register_upload_chunk_transaction(
                tmp_upload_path=path, upload_chunk_index=obs.sequence_id,
                checksum=hashlib.sha256(obs.payload_bytes).hexdigest(),
                size_bytes=len(obs.payload_bytes), actual_duration=duration)
            if result.get("duplicate"):
                return "duplicate_ignored"
            self.manager.enqueue_ready_upload_chunk(self.project)
            return "accepted"
        except (ValueError, RuntimeError) as exc:
            raise HarnessError("Invalid or conflicting video chunk.", 422) from exc
        finally:
            path.unlink(missing_ok=True)

    def _note(self, obs, text, seconds, frame_path=None):
        # Explicit text and producer annotations are separate from automatically segmented video.
        event_id = "note_" + uuid4().hex
        frames = [{"timestamp": seconds, "path": frame_path}] if frame_path else []
        self.short.append_events([{
            "event_id": event_id, "start_time": seconds, "end_time": seconds,
            "event_caption_refined": text, "status": "refined", "keyframes": frames,
            "source": obs.source_id, "stream_id": obs.stream_id, "annotation": True,
        }])
        if not frame_path:
            self.current.update_from_chunk(
                {"start_time": seconds, "end_time": seconds}, [],
                [{"start": seconds, "end": seconds, "text": text, "note_id": event_id, "segment_id": event_id}])

    def ingest(self, obs):
        if obs.modality == "video":
            return self._video(obs)
        elapsed = time.monotonic_ns() - self.started
        origin = self.origins.setdefault((obs.source_id, obs.clock_id), obs.source_timestamp_ns - elapsed)
        ms = max(0, (obs.source_timestamp_ns - origin) // 1_000_000)
        if obs.modality == "text":
            self._note(obs, obs.payload_text.strip(), ms / 1000)
            return "accepted"
        index = self.last_index[obs.modality] + 1
        common = dict(sessions_root=self.directory.parent, relative_ts_ms=ms, source=obs.source_id,
                      source_ts_ms=obs.source_timestamp_ns // 1_000_000,
                      timestamp_source=obs.clock_id, format=obs.encoding)
        if obs.modality == "image":
            result = ingest_frame(self.project, self.sid, obs.payload_bytes, frame_index=index, **common)
        else:
            result = ingest_audio_chunk(self.project, self.sid, obs.payload_bytes, audio_index=index,
                                        duration_ms=obs.duration_ns // 1_000_000 if obs.duration_ns else None,
                                        enqueue_asr=True, **common)
        status = result.get("status")
        if result.get("_http_status_code", 200) >= 400:
            raise HarnessError("EM²Mem rejected the media input. Check encoding and size.", 422)
        if status not in {"frame_received", "audio_chunk_received"}:
            return status
        self.last_index[obs.modality] = index
        obs.payload_ref = result.get("saved_path") or ""
        if result.get("mcur_error") or result.get("frame_mst_error") or (result.get("asr_enqueue") or {}).get("error"):
            raise HarnessError("Media saved, but a memory update failed.", 503)
        self._notify_events(result.get("frame_mst"))
        if obs.modality == "image" and obs.metadata.get("caption"):
            self._note(obs, str(obs.metadata["caption"]), ms / 1000, obs.payload_ref)
        return "accepted"
