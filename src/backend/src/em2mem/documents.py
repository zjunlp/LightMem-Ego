"""Immutable pages for large online JSON documents. No model dependencies."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from uuid import uuid4
import zlib

MARKER = "_em2mem_pages_v1"
PARTS = ".memory-pages"
_PAGE = 32 * 1024
_MAX_PAGE = _PAGE * 2


def _pages(payload):
    # Align near a record boundary so an edit can resynchronize with the
    # following records. Append-only arrays keep all their completed pages.
    start = 0
    while len(payload) - start > _MAX_PAGE:
        offset = payload.find(b'},{', start + _PAGE, start + _MAX_PAGE)
        end = offset + 2 if offset >= 0 else start + _PAGE
        yield payload[start:end]
        start = end
    yield payload[start:]


def _atomic(path, data):
    tmp = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        with tmp.open("xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def _directory(path):
    directory = path.parent / PARTS
    if directory.is_symlink():
        raise ValueError("Invalid memory page directory")
    return directory


def _page_path(directory, key):
    if not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key):
        raise ValueError("Invalid memory page ID")
    path = directory / key
    if path.is_symlink():
        raise ValueError("Invalid memory page")
    return path


def publish(path, value, threshold):
    """Commit pages first, then replace the small manifest in one rename."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The backend already uses pydantic. Its native encoder produces compact
    # UTF-8 directly, without a second copy of a large Unicode string.
    try:
        from pydantic_core import to_json
    except ImportError:
        raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    else:
        raw = to_json(value, inf_nan_mode="constants")
    if threshold <= 0 or len(raw) < threshold:
        _atomic(path, raw)
        return
    directory = _directory(path)
    directory.mkdir(exist_ok=True)
    keys = []
    for block in _pages(raw):
        key = hashlib.sha256(block).hexdigest()
        target = _page_path(directory, key)
        if not target.exists():
            _atomic(target, zlib.compress(block, level=1))
        keys.append(key)
    # Ensure the newly named pages are durable before the pointer is visible.
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    manifest = {MARKER: keys, "size": len(raw), "digest": hashlib.sha256(raw).hexdigest()}
    _atomic(path, json.dumps(manifest, separators=(",", ":")).encode())


def expand(path, manifest):
    directory = _directory(Path(path))
    raw = bytearray()
    for key in manifest[MARKER]:
        page = _page_path(directory, key)
        decoder = zlib.decompressobj()
        try:
            with page.open("rb") as stream:
                block = decoder.decompress(stream.read(_MAX_PAGE + 1024), _MAX_PAGE + 1)
        except zlib.error as exc:
            raise ValueError("Corrupt memory page") from exc
        if (not decoder.eof or decoder.unused_data or len(block) > _MAX_PAGE
                or hashlib.sha256(block).hexdigest() != key):
            raise ValueError("Invalid memory page content")
        raw.extend(block)
    if len(raw) != manifest["size"] or hashlib.sha256(raw).hexdigest() != manifest["digest"]:
        raise ValueError("Memory document does not match manifest")
    return json.loads(raw)


def load_document(path):
    value = json.loads(Path(path).read_bytes())
    if isinstance(value, dict) and MARKER in value:
        return expand(path, value)
    return value


def copy_component(source, target):
    """Snapshot only referenced pages. Ordinary writable files are always copied."""
    prefix = ('{"' + MARKER + '":').encode()

    def copy_file(src, dst):
        result = shutil.copy2(src, dst)
        dst = Path(dst)
        if dst.suffix != ".json":
            return result
        with dst.open("rb") as stream:
            if stream.read(len(prefix)) != prefix:
                return result
            stream.seek(0)
            keys = json.load(stream)[MARKER]
        originals = _directory(Path(src))
        copies = _directory(dst)
        copies.mkdir(exist_ok=True)
        for key in set(keys):
            page = _page_path(originals, key)
            link = copies / key
            if not link.exists():
                try:
                    os.link(page, link)
                except OSError:
                    shutil.copyfile(page, link)
        return result

    shutil.copytree(source, target, ignore=shutil.ignore_patterns(PARTS), copy_function=copy_file)


def export_json(source, destination):
    """Create an ordinary standalone JSON file without overwriting existing data."""
    value = load_document(source)
    with Path(destination).open("x", encoding="utf-8") as output:
        json.dump(value, output, ensure_ascii=False, separators=(",", ":"))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=export_json.__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    export_json(args.source, args.destination)
