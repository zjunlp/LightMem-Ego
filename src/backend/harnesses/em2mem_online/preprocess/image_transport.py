"""Bounded CPU image transport for OpenAI-compatible multimodal requests."""
import base64
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from io import BytesIO
from pathlib import Path
from threading import Lock

from PIL import Image, ImageOps

from config_values import env_bool

_JPEG = "data:image/jpeg;base64,"
_POOL = ThreadPoolExecutor(max_workers=4, thread_name_prefix="media-encode")


class EncodedCache:
    """Only hold encoded data, never PIL objects, image handles or model clients."""

    def __init__(self, max_bytes=64 << 20, max_items=500):
        self.lock = Lock()
        self.rows = OrderedDict()
        self.max_bytes = max_bytes
        self.max_items = max_items
        self.size = self.requests = self.hits = 0

    def get(self, key):
        with self.lock:
            self.requests += 1
            if key in self.rows:
                self.hits += 1
                self.rows.move_to_end(key)
                return self.rows[key][0]

    def put(self, key, value):
        size = len(value) if isinstance(value, str) else sum(map(len, value))
        if size > self.max_bytes:
            return
        with self.lock:
            if key in self.rows:
                self.size -= self.rows.pop(key)[1]
            self.rows[key] = (value, size)
            self.size += size
            while self.size > self.max_bytes or len(self.rows) > self.max_items:
                self.size -= self.rows.popitem(last=False)[1][1]

    def clear(self):
        with self.lock:
            self.rows.clear()
            self.size = self.hits = self.requests = 0

    def stats(self):
        with self.lock:
            return dict(cache_size=len(self.rows), max_cache_size=self.max_items,
                        cache_bytes=self.size, cache_hit_rate=self.hits / max(1, self.requests))


CACHE = EncodedCache()


def file_key(path):
    path = Path(path).resolve(strict=True)
    stat = path.stat()
    return str(path), stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_size


def _thumbnail(source, bounds):
    # JPEG IDCT downsampling happens before materializing the full RGB image.
    if source.format == "JPEG":
        scale = min(bounds[0] / source.width, bounds[1] / source.height, 1)
        source.draft("RGB", (max(1, round(source.width * scale)), max(1, round(source.height * scale))))
    image = ImageOps.exif_transpose(source) if source.getexif().get(274, 1) != 1 else source
    if image.mode != "RGB":
        image = image.convert("RGB")
    image.thumbnail(bounds, Image.Resampling.BILINEAR)
    return image


def _jpeg(image, quality):
    buf = BytesIO()
    image.save(buf, "JPEG", quality=quality, optimize=True)
    return base64.b64encode(buf.getbuffer()).decode("ascii")


def encode_image(image, bounds=(768, 768), quality=82):
    if isinstance(image, Image.Image):
        # A caller-owned PIL image is mutable, even if it has a filename.
        return _jpeg(_thumbnail(image.copy(), bounds), quality)
    identity = file_key(image)
    key = ("image", identity, tuple(bounds), quality)
    cached = CACHE.get(key)
    if cached is not None:
        return cached
    with open(image, "rb") as handle, Image.open(handle) as source:
        # Don't apply another lossy pass to already compact camera thumbnails.
        if (source.format == "JPEG" and source.mode == "RGB" and identity[-1] <= 16384
                and source.width <= bounds[0] and source.height <= bounds[1]
                and not source.getexif() and all(name == "APP0" for name, _ in source.applist)):
            source.load()
            handle.seek(0)
            result = base64.b64encode(handle.read()).decode("ascii")
        else:
            result = _jpeg(_thumbnail(source, bounds), quality)
    CACHE.put(key, result)
    return result


def image_url(path):
    return _JPEG + encode_image(path)


def ordered_map(fn, values):
    items = list(values)
    return list(map(fn, items)) if len(items) < 2 else list(_POOL.map(fn, items))


def frame_capacity(slots):
    return 2 * slots if slots > 0 and env_bool("EM2MEM_TEMPORAL_PACKING", True) else slots


def temporal_groups(frames, slots):
    """Minimize changes across paired captures while respecting the image block cap."""
    n = len(frames)
    if slots <= 0 or n <= slots:
        return [(frame,) for frame in frames]
    if n > slots * 2:
        raise ValueError("Select at most two frames per image block before packing")
    # Dynamic programming over the ordered sequence. A high-motion boundary
    # costs more to pair. Prefer a single full-size image around such changes.
    pairs = n - slots
    if pairs == slots:
        return [tuple(frames[i:i + 2]) for i in range(0, n, 2)]
    # costs[i][k] is the minimum cost of placing k pairs in the first i frames.
    costs = [[0.0] + [float("inf")] * pairs for _ in range(n + 1)]
    for i in range(2, n + 1):
        change = max(0.0, float(frames[i - 1].get("diff_score") or 0))
        for k in range(1, min(i // 2, pairs) + 1):
            costs[i][k] = min(costs[i - 1][k], costs[i - 2][k - 1] + change)
    groups = []
    while n:
        pair = pairs > 0 and costs[n][pairs] < costs[n - 1][pairs]
        start = n - (2 if pair else 1)
        groups.append(tuple(frames[start:n]))
        n = start
        pairs -= int(pair)
    groups.reverse()
    return groups


def _canvas(paths, *, quality=82):
    if len(paths) == 1:
        return image_url(paths[0])
    key = ("pair", quality, *(file_key(path) for path in paths))
    cached = CACHE.get(key)
    if cached is not None:
        return cached
    images = []
    for path in paths:
        with Image.open(path) as source:
            images.append(_thumbnail(source, (512, 384)).copy())
    width = max(im.width for im in images)
    sheet = Image.new("RGB", (width, sum(im.height for im in images) + 4), (24, 24, 24))
    sheet.paste(images[0], ((width - images[0].width) // 2, 0))
    sheet.paste(images[1], ((width - images[1].width) // 2, images[0].height + 4))
    result = _JPEG + _jpeg(sheet, quality)
    CACHE.put(key, result)
    return result


def frame_blocks(directory, frames, slots, *, numbered=False):
    """Each canvas stays within one event. Use capture IDs or original time/path labels."""
    # Realtime requests with many images pay upload and per-image overhead.
    # Keep every capture, and preserve standalone resolution for short events.
    pack = (numbered and slots > 0 and len(frames) >= 5
            and env_bool("EM2MEM_TEMPORAL_PACKING", True))
    if pack:
        slots = min(slots, (len(frames) + 1) // 2)
    groups = temporal_groups(frames, slots)
    paths = [tuple(directory / frame["path"] for frame in group) for group in groups]
    blocks = []
    index = 1
    urls = ordered_map(lambda pair: _canvas(pair, quality=76 if pack else 82), paths)
    for group, url in zip(groups, urls, strict=True):
        if numbered:
            label = f"ID {index}" if len(group) == 1 else f"TOP ID {index}, BOTTOM ID {index + 1}"
            blocks.append({"type": "text", "text": label})
            index += len(group)
        elif len(group) == 1 and len(groups) < len(frames):
            frame = group[0]
            blocks.append({"type": "text", "text": f"Single capture: {frame.get('timestamp', '?')}s {frame['path']}"})
        elif len(group) == 2:
            labels = [f"{position}: {frame.get('timestamp', '?')}s {frame['path']}"
                      for position, frame in zip(("TOP", "BOTTOM"), group)]
            blocks.append({"type": "text", "text": "Two separate captures. " + " | ".join(labels)})
        blocks.append({"type": "image_url", "image_url": {"url": url}})
    return blocks
