"""Internal framed IPC. One small JSON header followed by unmodified image bytes."""

import json
import struct
from dataclasses import dataclass

LENGTH = struct.Struct("!I")
MAX_HEADER = 128 * 1024
MAX_PAYLOAD = 24 * 1024 * 1024


@dataclass(frozen=True)
class Capture:
    t: float
    data: bytes
    role: str = "CURRENT"


def pack(message, images=()):
    sizes = [len(frame.data) for frame in images]
    if sum(sizes) > MAX_PAYLOAD:
        raise ValueError("Frame batch exceeds the IPC limit")
    if images:
        message = dict(message, images=[[f.t, f.role, n] for f, n in zip(images, sizes)])
    header = json.dumps(message, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    if len(header) > MAX_HEADER:
        raise ValueError("Message exceeds the IPC limit")
    return LENGTH.pack(len(header)) + header + b"".join(f.data for f in images)


def read_message(stream):
    data = stream.read(LENGTH.size)
    if not data:
        raise EOFError
    (size,) = LENGTH.unpack(data)
    if size > MAX_HEADER:
        raise ValueError("Invalid header")
    row = json.loads(stream.read(size))
    frames = []
    remaining = MAX_PAYLOAD
    for t, role, n in row.pop("images", []):
        if not 0 < n <= remaining:
            raise ValueError("Invalid frame size")
        data = stream.read(n)
        if len(data) != n:
            raise EOFError
        frames.append(Capture(t, data, role))
        remaining -= n
    return row, frames
