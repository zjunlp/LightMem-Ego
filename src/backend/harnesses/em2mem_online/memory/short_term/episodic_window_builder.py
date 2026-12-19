from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import json
import os
import re
from pathlib import Path
from typing import Any

from config_values import env_bool
from ..build_policy import realtime_build
from harnesses.em2mem_online.preprocess.io_utils import utc_now_iso
from harnesses.em2mem_online.preprocess.image_transport import image_url, ordered_map
from harnesses.em2mem_online.preprocess.vlm_captioner import select_keyframes_for_vlm
from harnesses.em2mem_online.memory.long_term.visual_summary import (
    VISUAL_SUMMARY_SYSTEM_PROMPT,
    visual_summary_from_evidence,
)
from harnesses.em2mem_online.memory.long_term.frame_captions import merge_frame_captions, short_term_frame_captions
from harnesses.em2mem_online.memory.time import keyframe_path_seconds, seconds_value
from harnesses.em2mem_online.reasoning.llm_config import (
    external_openai_api_key,
    external_openai_base_url,
    external_openai_model,
    reasoning_options,
    merge_local_chat_request_kwargs,
    chat_response_text,
)

SYSTEM_PROMPT = """You are building a 30-second episodic memory unit for a long-video memory system.

You are given a chronological list of refined micro-events within this 30-second window. Each micro-event has timestamps,
refined captions, transcripts, actions, objects, entities, and state changes.

Rules:
1. Only use information supported by the refined micro-events and transcript.
2. Do not infer hidden intentions or identities.
3. Use generic entity names when uncertain.
4. Preserve temporal order.
5. Keep source_micro_event_ids unchanged.
6. Return valid JSON only."""


USER_PROMPT_TEMPLATE = """30-second window:
- window_id: {window_id}
- time range: {start_time} to {end_time} seconds

Chronological refined micro-events:
{events_json}

Aggregate these refined micro-events into one coherent 30-second episodic memory. Do not simply concatenate the captions.

Return JSON with exactly these fields:
caption
fine_caption
scene
main_actions
state_changes
visual_objects
entities
transcript_summary
source_micro_event_ids
confidence"""


def _clean_text(value: Any) -> str:
    return re.sub(r"\s+", " ", str(value or "")).strip()


def _extract_json_object(text: str) -> dict[str, Any]:
    cleaned = str(text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        obj = json.loads(cleaned)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in 30s episodic response.")
    obj = json.loads(match.group(0))
    if not isinstance(obj, dict):
        raise ValueError("30s episodic response JSON is not an object.")
    return obj


def _looks_like_unsupported_reasoning(exc: Exception) -> bool:
    text = repr(exc).lower()
    has_reasoning_field = "reasoning_effort" in text or "reasoning" in text
    has_unsupported_signal = (
        "unsupported" in text
        or "unrecognized" in text
        or "unknown" in text
        or "unexpected" in text
    )
    return has_reasoning_field and has_unsupported_signal


def _caption_for_event(event: dict[str, Any]) -> str:
    for key in ("event_caption_refined", "event_caption_fast", "event_caption_placeholder", "retrieval_text"):
        text = _clean_text(event.get(key))
        if text:
            return text
    return f"A micro-event occurs from {event.get('start_time')}s to {event.get('end_time')}s."


def _dedupe_list(values: list[Any]) -> list[Any]:
    output = []
    seen = set()
    for value in values:
        key = json.dumps(value, ensure_ascii=False, sort_keys=True) if isinstance(value, (dict, list)) else str(value)
        if key in seen:
            continue
        seen.add(key)
        output.append(value)
    return output


def _event_keyframe_paths(event: dict[str, Any]) -> list[str]:
    paths = []
    for frame in event.get("keyframes", []) or []:
        if isinstance(frame, dict) and frame.get("path"):
            paths.append(str(frame["path"]))
    for path in event.get("keyframe_paths", []) or []:
        if path:
            paths.append(str(path))
    return _dedupe_list(paths)


def _event_keyframe_captions(event: dict[str, Any]) -> list[dict[str, Any]]:
    return short_term_frame_captions(event)


def _event_payload(event: dict[str, Any]) -> dict[str, Any]:
    return {
        "event_id": event.get("event_id"),
        "start_time": event.get("start_time"),
        "end_time": event.get("end_time"),
        "status": event.get("status"),
        "refined_caption": event.get("event_caption_refined"),
        "transcript": event.get("transcript"),
        "main_actions": event.get("main_actions", []) or [],
        "state_changes": event.get("state_changes", []) or [],
        "visual_objects": event.get("visual_objects", []) or [],
        "entities": event.get("entities", []) or [],
        "keyframes": [
            {
                "timestamp": frame.get("timestamp"),
                "path": frame.get("path"),
                "role": frame.get("role"),
                "caption": frame.get("caption") or frame.get("keyframe_caption"),
            }
            for frame in event.get("keyframes", []) or []
            if isinstance(frame, dict)
        ],
    }


class MSTEpisodicWindowBuilder:
    def __init__(
        self,
        backend: str | None = None,
        model: str | None = None,
        timeout: float | None = None,
        retries: int | None = None,
    ) -> None:
        self.backend = (backend or os.getenv("EM2MEM_MST_EPISODIC_BACKEND", "openai")).strip().lower()
        if self.backend == "openai" and realtime_build():
            self.backend = "rule"
        self.model = model or external_openai_model()
        self.timeout = float(timeout or os.getenv("EM2MEM_MST_EPISODIC_TIMEOUT", "120"))
        self.retries = int(retries if retries is not None else os.getenv("EM2MEM_MST_EPISODIC_RETRIES", "3"))
        self.max_visual_images = max(1, int(os.getenv("EM2MEM_MST_EPISODIC_VISUAL_MAX_IMAGES", "8")))
        self._client = None

    def build_episode(
        self,
        window: dict[str, Any],
        events: list[dict[str, Any]],
        *,
        session_id: str,
        session_dir: Path,
        version: int = 1,
    ) -> dict[str, Any]:
        ordered_events = sorted(events, key=lambda item: (float(item.get("start_time", 0.0)), str(item.get("event_id", ""))))
        if not ordered_events:
            raise ValueError(f"No micro-events for ready window {window.get('window_id')}")
        invalid = [event.get("event_id") for event in ordered_events if event.get("status") not in {"refined", "final"}]
        if invalid:
            raise ValueError(f"Window {window.get('window_id')} contains non-refined events: {invalid}")

        source_ids = [str(event.get("event_id")) for event in ordered_events if event.get("event_id")]
        start = float(window.get("start_time", ordered_events[0].get("start_time", 0.0)) or 0.0)
        end = float(window.get("end_time", ordered_events[-1].get("end_time", start)) or start)
        episode_id = f"mst_ep_{int(round(start)):06d}_{int(round(end)):06d}"
        segment_id = f"seg_{int(round(start)):06d}_{int(round(end)):06d}"

        transcripts = _dedupe_list([_clean_text(event.get("transcript")) for event in ordered_events if _clean_text(event.get("transcript"))])
        transcript_segments = []
        seen_segments = set()
        for event in ordered_events:
            for segment in event.get("transcript_segments", []) or []:
                if not isinstance(segment, dict):
                    continue
                key = (
                    segment.get("start"),
                    segment.get("end"),
                    _clean_text(segment.get("text")),
                    segment.get("speaker"),
                )
                if key in seen_segments:
                    continue
                seen_segments.add(key)
                transcript_segments.append(segment)
        keyframe_paths = _dedupe_list([path for event in ordered_events for path in _event_keyframe_paths(event)])
        keyframe_captions = merge_frame_captions([item for event in ordered_events for item in _event_keyframe_captions(event)])
        # Visual observations depend on the actual frames, not the generated narrative.
        with ExitStack() as stack:
            visual = None
            if self.backend == "openai" and env_bool("EM2MEM_PARALLEL_EPISODE", False):
                from copy import copy

                pool = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="episode-visual"))
                visual = pool.submit(copy(self)._build_visual_summary, window, {}, keyframe_paths,
                                     keyframe_captions, " ".join(transcripts), session_dir)

            fallback_used = False
            error_debug = None
            raw_response_preview = None
            backend_used = self.backend
            try:
                if self.backend == "mock":
                    payload = self._aggregate_mock(window, ordered_events, source_ids)
                elif self.backend == "rule":
                    payload = self._aggregate_rule(window, ordered_events, source_ids)
                elif self.backend == "openai":
                    payload, raw_response_preview = self._aggregate_openai(window, ordered_events, source_ids)
                else:
                    raise ValueError(f"Unsupported episodic backend: {self.backend}")
            except Exception as exc:
                fallback_used = True
                backend_used = "rule"
                error_debug = f"{type(exc).__name__}: {exc}"
                payload = self._aggregate_rule(window, ordered_events, source_ids)

            payload_source_ids = [str(x) for x in payload.get("source_micro_event_ids", []) or []]
            if set(payload_source_ids) != set(source_ids):
                payload["source_micro_event_ids"] = source_ids

            if visual is not None:
                visual_summary, visual_status, visual_debug = visual.result()
            else:
                visual_summary, visual_status, visual_debug = self._build_visual_summary(
                    window, payload, keyframe_paths, keyframe_captions, " ".join(transcripts), session_dir,
                )
        generated_captions = [{**row, "source_episode_id": episode_id}
                              for row in visual_debug.get("keyframe_captions", [])]
        keyframe_captions = merge_frame_captions(keyframe_captions + generated_captions)
        source_micro_events = [
            {
                "event_id": event.get("event_id"),
                "start_time": event.get("start_time"),
                "end_time": event.get("end_time"),
                "caption": _caption_for_event(event),
                **({"visual_unavailable": True} if (event.get("refine") or {}).get("media_rejected") else {}),
                "main_actions": event.get("main_actions", []),
                "state_changes": event.get("state_changes", []),
                "status": event.get("status"),
                "version": event.get("version"),
            }
            for event in ordered_events
        ]

        now = utc_now_iso()
        return {
            "episode_id": episode_id,
            "session_id": session_id,
            "segment_id": segment_id,
            "start_time": start,
            "end_time": end,
            "duration": round(max(0.0, end - start), 3),
            "status": "complete",
            "version": int(version),
            "caption": _clean_text(payload.get("caption")) or "A refined 30-second episodic memory is available.",
            "fine_caption": _clean_text(payload.get("fine_caption")) or _clean_text(payload.get("caption")),
            "visual_summary": visual_summary,
            "visual_summary_status": visual_status,
            "visual_summary_debug": visual_debug,
            "visual_observations": visual_debug.get("visual_observations", []),
            "scene": _clean_text(payload.get("scene")),
            "transcript": " ".join(transcripts),
            "transcript_segments": transcript_segments,
            "transcript_summary": _clean_text(payload.get("transcript_summary")),
            "main_actions": payload.get("main_actions", []) if isinstance(payload.get("main_actions"), list) else [],
            "state_changes": payload.get("state_changes", []) if isinstance(payload.get("state_changes"), list) else [],
            "visual_objects": payload.get("visual_objects", []) if isinstance(payload.get("visual_objects"), list) else [],
            "entities": payload.get("entities", []) if isinstance(payload.get("entities"), list) else [],
            "keyframe_paths": keyframe_paths,
            "keyframe_captions": keyframe_captions,
            "source_micro_event_ids": source_ids,
            "source_micro_events": source_micro_events,
            "refined_event_count": sum(1 for event in ordered_events if event.get("status") in {"refined", "final"}),
            "provisional_event_count": sum(1 for event in ordered_events if event.get("status") not in {"refined", "final"}),
            "completeness_score": 1.0,
            "confidence": float(payload.get("confidence", 0.75) or 0.75),
            "source": {
                "type": "mst_micro_event_aggregation",
                "generator": "Stage5B2",
                "backend": backend_used,
            },
            "aggregation_debug": {
                "backend_requested": self.backend,
                "backend_used": backend_used,
                "model": self.model if backend_used == "openai" else None,
                "fallback_used": fallback_used,
                "error_debug": error_debug,
                "raw_response_preview": raw_response_preview,
            },
            "created_at": now,
            "updated_at": now,
        }

    def _build_visual_summary(
        self,
        window: dict[str, Any],
        payload: dict[str, Any],
        paths: list[str],
        frame_captions: list[dict[str, Any]],
        transcript: str,
        session_dir: Path,
    ) -> tuple[str, str, dict[str, Any]]:
        if self.backend != "openai":
            summary = visual_summary_from_evidence({**payload, "keyframe_captions": frame_captions})
            return summary, "derived" if summary else "unavailable", {"source": "visual_metadata"}

        metadata = {frame["path"]: frame for frame in frame_captions if isinstance(frame, dict) and frame.get("path")}
        frames = [
            {"path": path, "timestamp": metadata.get(path, {}).get("timestamp", keyframe_path_seconds(path))}
            for path in paths if (session_dir / path).is_file()
        ]
        frames = select_keyframes_for_vlm(frames, self.max_visual_images)
        debug: dict[str, Any] = {"source": "vlm_keyframes", "model": self.model, "keyframe_paths": [f["path"] for f in frames], "error": None}
        described_paths = {row["path"] for row in frame_captions if isinstance(row, dict) and row.get("path")
                           and (row.get("caption") or row.get("description"))}
        missing = [frame for frame in frames if frame["path"] not in described_paths]
        if not frames:
            return "", "unavailable", debug

        try:
            if self._client is None:
                from openai import OpenAI
                self._client = OpenAI(api_key=external_openai_api_key(), base_url=external_openai_base_url(), timeout=self.timeout, max_retries=0)
            content: list[dict[str, Any]] = [{"type": "text", "text": json.dumps({
                "window": window,
                "weak_text_context": {"caption": payload.get("fine_caption") or payload.get("caption"), "transcript": transcript},
                "frames_needing_descriptions": missing,
                "instruction": "Return JSON with visual_summary and keyframe_captions for the listed attached frames lacking saved descriptions. Generate the summary independently from the images. Text is weak context, not visual evidence.",
            }, ensure_ascii=False)}]
            urls = ordered_map(image_url, (session_dir / frame["path"] for frame in frames))
            for frame, url in zip(frames, urls, strict=True):
                content.append({"type": "text", "text": f"Keyframe at {frame['timestamp']} seconds; path: {frame['path']}"})
                content.append({"type": "image_url", "image_url": {"url": url}})
            visual_prompt = VISUAL_SUMMARY_SYSTEM_PROMPT
            messages = [{"role": "system", "content": visual_prompt}, {"role": "user", "content": content}]
            last_exc = None
            for _ in range(max(1, self.retries)):
                try:
                    kwargs = merge_local_chat_request_kwargs(reasoning_options(self.model), enabled=False)
                    kwargs["response_format"] = {"type": "json_object"}
                    try:
                        response = self._client.chat.completions.create(model=self.model, messages=messages, **kwargs)
                    except Exception as exc:
                        if not _looks_like_unsupported_reasoning(exc):
                            raise
                        response = self._client.chat.completions.create(model=self.model, messages=messages, response_format={"type": "json_object"})
                    result = _extract_json_object(chat_response_text(response))
                    summary = result.get("visual_summary")
                    if not isinstance(summary, str) or not summary.strip():
                        raise ValueError("Visual summary response is missing a nonempty string visual_summary.")
                    captions = []
                    raw_captions = result.get("keyframe_captions")
                    for caption in raw_captions if isinstance(raw_captions, list) else []:
                        if not isinstance(caption, dict) or not isinstance(caption.get("caption"), str) or not caption["caption"].strip():
                            continue
                        timestamp = seconds_value(caption.get("timestamp"))
                        matched = next((frame for frame in missing if caption.get("path") == frame["path"]
                            and timestamp is not None and frame.get("timestamp") is not None
                            and abs(timestamp-float(frame["timestamp"])) < 0.01), None)
                        if matched:
                            captions.append({"timestamp": matched["timestamp"], "path": matched["path"],
                                "caption": caption["caption"].strip(), "description_source": "long_term_visual_keyframes"})
                    debug["keyframe_captions"] = merge_frame_captions(captions)
                    debug["missing_caption_paths"] = [frame["path"] for frame in missing
                        if frame["path"] not in {row["path"] for row in captions}]
                    observations = []
                    for observation in result.get("visual_observations", []) or []:
                        if not isinstance(observation, dict) or not isinstance(observation.get("description"), str):
                            continue
                        try:
                            timestamp = float(observation.get("timestamp"))
                        except (TypeError, ValueError):
                            continue
                        matched = next((frame for frame in frames if observation.get("path") == frame["path"] and frame.get("timestamp") is not None and abs(timestamp-float(frame["timestamp"])) < 0.01), None)
                        if matched:
                            observations.append({"timestamp": matched["timestamp"], "path": matched["path"], "description": observation["description"].strip()})
                    debug["visual_observations"] = observations[:12]
                    return _clean_text(summary), "generated", debug
                except Exception as exc:
                    last_exc = exc
            raise RuntimeError(f"Visual summary generation failed after {self.retries} attempts: {last_exc}")
        except Exception as exc:
            debug["error"] = f"{type(exc).__name__}: {exc}"
            return "", "failed", debug

    def _aggregate_mock(self, window: dict[str, Any], events: list[dict[str, Any]], source_ids: list[str]) -> dict[str, Any]:
        start = window.get("start_time")
        end = window.get("end_time")
        captions = [_caption_for_event(event) for event in events]
        return {
            "caption": f"Mock 30-second memory from {start}s to {end}s covering {len(events)} refined micro-events.",
            "fine_caption": " ".join(captions),
            "scene": "",
            "main_actions": [],
            "state_changes": [],
            "visual_objects": [],
            "entities": [],
            "transcript_summary": "",
            "source_micro_event_ids": source_ids,
            "confidence": 0.5,
        }

    def _aggregate_rule(self, window: dict[str, Any], events: list[dict[str, Any]], source_ids: list[str]) -> dict[str, Any]:
        captions = []
        actions = []
        states = []
        objects = []
        entities = []
        transcripts = []
        scenes = []
        for event in events:
            captions.append(f"{float(event.get('start_time', 0.0)):.1f}-{float(event.get('end_time', 0.0)):.1f}s: {_caption_for_event(event)}")
            actions.extend(event.get("main_actions", []) or [])
            states.extend(event.get("state_changes", []) or [])
            objects.extend(event.get("visual_objects", []) or [])
            entities.extend(event.get("entities", []) or [])
            if _clean_text(event.get("transcript")):
                transcripts.append(_clean_text(event.get("transcript")))
            if _clean_text(event.get("scene")):
                scenes.append(_clean_text(event.get("scene")))
        fine_caption = " ".join(captions)
        first_caption = _caption_for_event(events[0])
        caption = first_caption if len(events) == 1 else f"{first_caption} The window contains {len(events)} refined micro-events in sequence."
        return {
            "caption": caption,
            "fine_caption": fine_caption,
            "scene": _dedupe_list(scenes)[0] if scenes else "",
            "main_actions": _dedupe_list(actions),
            "state_changes": _dedupe_list(states),
            "visual_objects": _dedupe_list(objects),
            "entities": _dedupe_list(entities),
            "transcript_summary": " ".join(_dedupe_list(transcripts)),
            "source_micro_event_ids": source_ids,
            "confidence": 0.68,
        }

    def _aggregate_openai(
        self,
        window: dict[str, Any],
        events: list[dict[str, Any]],
        source_ids: list[str],
    ) -> tuple[dict[str, Any], str]:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise RuntimeError("openai package is required for EM2MEM_MST_EPISODIC_BACKEND=openai") from exc
        if self._client is None:
            self._client = OpenAI(
                api_key=external_openai_api_key(),
                base_url=external_openai_base_url(),
                timeout=self.timeout,
            )
        events_json = json.dumps([_event_payload(event) for event in events], ensure_ascii=False, indent=2)
        user_text = USER_PROMPT_TEMPLATE.format(
            window_id=window.get("window_id"),
            start_time=window.get("start_time"),
            end_time=window.get("end_time"),
            events_json=events_json,
        )
        last_exc = None
        for _ in range(max(1, self.retries)):
            try:
                request_kwargs = merge_local_chat_request_kwargs(reasoning_options(self.model), enabled=False)
                request_kwargs["response_format"] = {"type": "json_object"}
                try:
                    response = self._client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_text},
                        ],
                        **request_kwargs,
                    )
                except Exception as exc:
                    if ("reasoning_effort" not in request_kwargs and "reasoning" not in request_kwargs) or not _looks_like_unsupported_reasoning(exc):
                        raise
                    response = self._client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": user_text},
                        ],
                    )
                raw_text = chat_response_text(response)
                payload = _extract_json_object(raw_text)
                payload["source_micro_event_ids"] = source_ids
                return payload, raw_text[:1000]
            except Exception as exc:
                last_exc = exc
        raise RuntimeError(f"OpenAI 30s episodic aggregation failed after {self.retries} attempts: {last_exc}")
