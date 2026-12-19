import json
import os
import re

import pytest
from PIL import Image

from harnesses.em2mem_online.memory.short_term.mst_to_episodic import _write_jsonl
from harnesses.em2mem_online.preprocess.image_transport import frame_blocks
from harnesses.em2mem_online.preprocess.io_utils import documents, read_json, write_memory_document


def test_append_only_reuses_pages_and_export_survives_removal(tmp_path, monkeypatch):
    monkeypatch.setenv("EM2MEM_PAGE_THRESHOLD_BYTES", "4096")
    active = tmp_path / "active" / "facts.json"
    rows = [{"doc": i, "data": "人物动作" * 100} for i in range(210)]
    write_memory_document(active, rows)
    keys = json.loads(active.read_text())[documents.MARKER]
    assert len(keys) > 3
    page = active.parent / documents.PARTS / keys[0]
    stamp = page.stat().st_ino
    frozen = tmp_path / "snapshot"
    documents.copy_component(active.parent, frozen)
    archived = frozen / active.name
    assert os.path.samefile(page, frozen / documents.PARTS / keys[0])
    write_memory_document(active, rows + [{"doc": 210}])
    new = json.loads(active.read_text())[documents.MARKER]
    assert new[: len(keys) - 1] == keys[:-1] and page.stat().st_ino == stamp
    assert read_json(active)[-1] == {"doc": 210}
    documents.copy_component(active.parent, tmp_path / "next")
    assert {p.name for p in (tmp_path / "next" / documents.PARTS).iterdir()} == set(new)
    monkeypatch.setenv("EM2MEM_PAGE_THRESHOLD_BYTES", "0")
    write_memory_document(active, rows[:1])
    assert json.loads(active.read_text()) == rows[:1]
    page.unlink()
    assert read_json(archived) == rows
    documents.export_json(archived, tmp_path / "export.json")
    assert json.loads((tmp_path / "export.json").read_text()) == rows
    with pytest.raises(FileExistsError):
        documents.export_json(archived, archived)


def test_page_copy_without_hardlinks(tmp_path, monkeypatch):
    active = tmp_path / "current" / "facts.json"
    documents.publish(active, [1], 1)

    def unavailable(*args):
        raise OSError("different volumes")

    monkeypatch.setattr(os, "link", unavailable)
    documents.copy_component(active.parent, tmp_path / "saved")
    assert read_json(tmp_path / "saved/facts.json") == [1]


def test_failed_publication_preserves_previous_snapshot(tmp_path, monkeypatch):
    path = tmp_path / "records.json"
    documents.publish(path, [1], 1)
    rename = os.replace

    def fail(src, dst):
        if dst == path:
            raise OSError("failed publication")
        rename(src, dst)

    monkeypatch.setattr(os, "replace", fail)
    with pytest.raises(OSError):
        documents.publish(path, [2], 1)
    assert documents.load_document(path) == [1]
    assert not list(tmp_path.rglob("*.tmp"))


def test_integrity_and_invalid_page_id(tmp_path):
    path = tmp_path / "events.json"
    documents.publish(path, ["first"], 1)
    manifest = json.loads(path.read_text())
    key = manifest[documents.MARKER][0]
    with pytest.raises(ValueError, match="manifest"):
        documents.expand(path, dict(manifest, size=1))
    (tmp_path / documents.PARTS / key).write_bytes(b"damage")
    with pytest.raises(ValueError, match="page"):
        read_json(path, default=[])
    manifest[documents.MARKER] = ["../events.json"]
    with pytest.raises(ValueError, match="ID"):
        documents.expand(path, manifest)


def test_jsonl_append_repair_and_retraction(tmp_path):
    path = tmp_path / "events.jsonl"
    rows = [{"data": i} for i in range(3)]
    _write_jsonl(path, rows[:1])
    original = path.stat().st_ino
    _write_jsonl(path, rows)
    assert original == path.stat().st_ino
    with path.open("ab") as stream:
        stream.write(b'{"unfinished"')
    _write_jsonl(path, rows)
    assert list(map(json.loads, path.read_text().splitlines())) == rows
    _write_jsonl(path, rows[1:])
    assert list(map(json.loads, path.read_text().splitlines())) == rows[1:]


@pytest.mark.parametrize("count,packing,images", [(4, 1, 4), (5, 1, 3), (8, 0, 8), (16, 1, 8)])
def test_numbered_transport_preserves_frame_bindings(tmp_path, monkeypatch, count, packing, images):
    monkeypatch.setenv("EM2MEM_TEMPORAL_PACKING", str(packing))
    frames = []
    for i in range(count):
        name = f"{i}.jpg"
        Image.new("RGB", (16, 16), (i, 0, 0)).save(tmp_path / name)
        frames.append(dict(path=name, timestamp=i))
    blocks = frame_blocks(tmp_path, frames, 8, numbered=True)
    assert len(blocks) == images * 2
    ids = [int(n) for block in blocks[::2] for n in re.findall(r"ID (\d+)", block["text"])]
    assert ids == list(range(1, count + 1))
