import asyncio
import base64
import json
from io import BytesIO
from types import SimpleNamespace

import pytest
from PIL import Image

from harnesses.em2mem_online.memory.short_term.micro_event_refiner import MicroEventRefiner
from harnesses.em2mem_online.preprocess import image_transport as media


@pytest.fixture(autouse=True)
def clean_cache():
    media.CACHE.clear()
    yield
    media.CACHE.clear()


def decode(encoded):
    return Image.open(BytesIO(base64.b64decode(encoded.split(",")[-1])))


def test_bounded_lru_and_replacement():
    cache = media.EncodedCache(max_bytes=6, max_items=2)
    cache.put(1, "aa")
    cache.put(2, ("b", "b"))
    assert cache.get(1) == "aa"
    cache.put(3, "cc")
    assert cache.get(2) is None
    cache.put(3, "c" * 5)
    assert cache.get(1) is None
    cache.put(4, "d" * 7)
    assert cache.stats()["cache_bytes"] == 5
    cache.clear()
    assert not cache.stats()["cache_size"]


def test_same_name_different_file_and_bounds(tmp_path):
    path = tmp_path / "f.jpg"
    Image.new("RGB", (160, 90), "red").save(path)
    assert base64.b64decode(media.encode_image(path)) == path.read_bytes()
    assert decode(media.encode_image(path, (80, 80))).size == (80, 45)
    first = media.encode_image(path)
    assert media.CACHE.stats()["cache_hit_rate"] == pytest.approx(1/3)
    other = tmp_path / "replacement.jpg"
    Image.new("RGB", (160, 90), "blue").save(other)
    other.replace(path)
    assert media.encode_image(path) != first
    assert media.ordered_map(media.encode_image, [path] * 32) == [media.encode_image(path)] * 32


def test_exif_and_mutable_image(tmp_path):
    image = Image.new("RGB", (256, 128), "blue")
    exif = Image.Exif()
    exif[274] = 6
    path = tmp_path / "portrait.jpg"
    image.save(path, exif=exif)
    assert decode(media.encode_image(path, (128, 128))).size == (64, 128)
    first = media.encode_image(image, (32, 32))
    image.paste("red", (0, 0, 256, 128))
    assert image.size == (256, 128)
    assert first != media.encode_image(image, (32, 32))


def test_pairing_respects_order_and_avoids_large_changes():
    frames = [dict(diff_score=x) for x in (0, 0.01, 0.98, 0.9, 0.02)]
    groups = media.temporal_groups(frames, 3)
    assert groups == [tuple(frames[:2]), (frames[2],), tuple(frames[3:])]
    assert media.temporal_groups(frames, 0) == [(x,) for x in frames]
    with pytest.raises(ValueError):
        media.temporal_groups(frames, 2)


@pytest.mark.parametrize("packing,expected", [("true", 16), ("false", 8)])
def test_event_packing_and_provenance(tmp_path, monkeypatch, packing, expected):
    monkeypatch.setenv("EM2MEM_TEMPORAL_PACKING", packing)
    frames = [dict(path=f"f{i}.jpg", timestamp=i) for i in range(16)]
    for i, f in enumerate(frames):
        Image.new("RGB", (64, 32), "red" if i % 2 == 0 else "blue").save(tmp_path / f["path"])
    event = dict(keyframes=[{"path": "missing.jpg"}, *reversed(frames)])
    content = []

    def create(**kwargs):
        content.extend(kwargs["messages"][-1]["content"])
        payload = dict(refined_caption="pan", visual_observations=[frames[0], dict(path="f0.jpg", timestamp=8)])
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))])

    refiner = MicroEventRefiner(model="test", max_images=8)
    refiner._client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    result = refiner._apply_payload(event, refiner._refine_openai(event, tmp_path))
    assert result["visual_observations"] == frames[:1]
    assert len(result["refine"]["observed_frames"]) == expected
    assert "missing.jpg" not in content[0]["text"]
    assert sum(item["type"] == "image_url" for item in content) == 8
    if expected == 16:
        assert result["refine"]["observed_frames"] == frames
        assert "TOP: 0s f0.jpg | BOTTOM: 1s f1.jpg" in content[1]["text"]
        image = decode(content[2]["image_url"]["url"])
        assert image.getpixel((32, 15))[0] > 230
        assert image.getpixel((32, 49))[2] > 230


def test_multimodal_prompt_is_ordered_and_never_mutated(tmp_path):
    from em2mem.llm.openai_gpt import OpenAIModel, OpenAIModelError

    model = OpenAIModel.__new__(OpenAIModel)
    model.max_size, model.quality = (64, 64), 85
    model.nframes, model.fps = 1, None
    assert model._calculate_sample_indices(None, 100) == [0]
    image = Image.new("RGB", (160, 90))
    prompt = [{"role": "user", "content": [
        {"type": "text", "text": "t=1"}, {"type": "image", "image": image},
        {"type": "text", "text": "t=2"}, {"type": "image", "image": image}]}]
    result = model._preprocess_prompt(prompt)
    assert [x["type"] for x in result[0]["content"]] == ["input_text", "input_image"] * 2
    assert model._preprocess_prompt(result) == result
    assert prompt[0]["content"][1]["image"] is image and image.size == (160, 90)
    with pytest.raises(OpenAIModelError):
        model._preprocess_prompt([{"content": {"type": "image", "image": tmp_path / "missing.jpg"}}])

    async def mock_send(data, **kwargs):
        return data

    model._generate_with_chat_fallback_async = mock_send
    assert asyncio.run(model._generate_single_prompt(prompt)) == result


def test_mixed_blocks_label_single_frames(tmp_path):
    frames = [dict(timestamp=i, path=f"f{i}.jpg", diff_score=s) for i, s in enumerate((0, .02, .9))]
    for frame in frames:
        Image.new("RGB", (32, 32)).save(tmp_path / frame["path"])
    blocks = media.frame_blocks(tmp_path, frames, 2)
    assert "TOP: 0s f0.jpg | BOTTOM: 1s f1.jpg" in blocks[0]["text"]
    assert blocks[2]["text"] == "Single capture: 2s f2.jpg"
