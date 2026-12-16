from __future__ import annotations

from pathlib import Path
import uuid


class MediaStore:
    """Stores raw uploaded frames/audio chunks under session-scoped media directories."""

    def __init__(self, media_root: Path) -> None:
        self.media_root = media_root
        self.media_root.mkdir(parents=True, exist_ok=True)

    def save_bytes(self, session_id: str, subdir: str, suffix: str, data: bytes) -> str:
        safe_session = "".join(ch for ch in session_id if ch.isalnum() or ch in ("-", "_")) or "session"
        target_dir = self.media_root / safe_session / subdir
        target_dir.mkdir(parents=True, exist_ok=True)
        filename = f"{uuid.uuid4().hex[:12]}.{suffix.lstrip('.')}"
        full_path = target_dir / filename
        full_path.write_bytes(data)
        return f"{subdir}/{filename}"

    def resolve_path(self, session_id: str, payload_ref: str) -> Path | None:
        safe_session = "".join(ch for ch in session_id if ch.isalnum() or ch in ("-", "_"))
        if safe_session != session_id or not safe_session or not payload_ref:
            return None
        base = (self.media_root / safe_session).resolve()
        candidate = (base / payload_ref).resolve()
        if not candidate.is_relative_to(base) or not candidate.is_file():
            return None
        if candidate.suffix.lower() not in {".jpg", ".jpeg", ".webp", ".png", ".wav", ".pcm", ".webm", ".mp4", ".mp3", ".m4a"}:
            return None
        return candidate
