from __future__ import annotations

from pathlib import Path

from storage.media_store import MediaStore


class MediaService:
    def __init__(self, media_store: MediaStore) -> None:
        self.media_store = media_store

    def resolve_session_media(self, session_id: str, payload_ref: str) -> Path | None:
        return self.media_store.resolve_path(session_id, payload_ref)
