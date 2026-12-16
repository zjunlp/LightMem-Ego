from __future__ import annotations

import json
from typing import Any

from .database import PlatformDatabase


class DeviceStore:
    def __init__(self, db: PlatformDatabase) -> None:
        self.db = db

    @staticmethod
    def _row_to_dict(row: Any) -> dict[str, Any]:
        return {
            "device_id": row["device_id"],
            "device_type": row["device_type"],
            "name": row["name"],
            "session_id": row["session_id"],
            "capture_profile": json.loads(row["capture_profile_json"]),
            "telemetry": json.loads(row["telemetry_json"]),
            "updated_at": row["updated_at"],
        }

    def save(self, device: dict[str, Any]) -> dict[str, Any]:
        self.db.execute(
            """
            INSERT OR REPLACE INTO devices (
                device_id, device_type, name, session_id,
                capture_profile_json, telemetry_json, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                device["device_id"],
                device["device_type"],
                device.get("name") or device["device_id"],
                device.get("session_id"),
                json.dumps(device.get("capture_profile") or {}, ensure_ascii=False),
                json.dumps(device.get("telemetry") or {}, ensure_ascii=False),
                device["updated_at"],
            ),
        )
        return device

    def get(self, device_id: str) -> dict[str, Any] | None:
        row = self.db.fetchone("SELECT * FROM devices WHERE device_id = ?", (device_id,))
        return self._row_to_dict(row) if row else None

    def list(self) -> list[dict[str, Any]]:
        rows = self.db.fetchall("SELECT * FROM devices ORDER BY updated_at DESC")
        return [self._row_to_dict(r) for r in rows]
