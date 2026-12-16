"""Build policies shared by persistent workers and inline streaming clients."""
import os

VISUAL_GAP_CAPTION = "Visual evidence unavailable for this interval."


def realtime_build():
    """Reuse VLM observations without a second model pass over the same window."""
    return os.getenv("EM2MEM_BUILD_PROFILE", "").strip().lower() == "realtime"


def visual_gap(event):
    """Preserve a timed gap and its independent transcript, never retry rejected media."""
    return dict(event, status="final", needs_refine=False, refined_stale=False,
                keyframes=[], evidence_frames=[], keyframe_paths=[], keyframe_captions=[], visual_observations=[],
                visual_objects=[], main_actions=[], state_changes=[], entities=[],
                event_caption_refined=VISUAL_GAP_CAPTION,
                refine={"media_rejected": True}, confidence=0.0,
                version=int(event.get("version") or 1) + 1)
