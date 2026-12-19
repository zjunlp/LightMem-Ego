"""Fetch the CPU speech assets once. Serving and inference work offline."""

import argparse
import hashlib
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
import urllib.request

RELEASES = "https://github.com/k2-fsa/sherpa-onnx/releases/download/"
ASSETS = {
    "asr-models/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20.tar.bz2": "27ffbd9ee24ad186d99acc2f6354d7992b27bcab490812510665fa8f9389c5f8",
    "asr-models/silero_vad.onnx": "9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6",
}
MATCHA = {
    "tts-models/matcha-icefall-zh-en.tar.bz2": "271b804af570400d3bcdcb53bf6e53cc9f75180ee763b9f13eb5eaf2b0d086ef",
    "vocoder-models/vocos-16khz-univ.onnx": "b599142a1fb8ff03de3e84ac35ff537c619e56f4267a6fe894851a42844acf9e",
}
MELO = {
    "tts-models/vits-melo-tts-zh_en.tar.bz2": "e58351ed7149f290a54534538badd4077cdbe6fddc964b24d0bee870415d1514"
}


def install(root, asset, digest, cache):
    name = Path(asset).name
    folder = root / "matcha-icefall-zh-en" if name.startswith("vocos-") else root
    target = folder / name.removesuffix(".tar.bz2")
    if target.exists():
        print("Already present", target.name)
        return
    with TemporaryDirectory(dir=root) as work:
        path = Path(work) / name
        if cache and (cache / name).is_file():
            shutil.copyfile(cache / name, path)
        else:
            print("Downloading", name, flush=True)
            with urllib.request.urlopen(RELEASES + asset, timeout=120) as src, path.open("wb") as dest:
                shutil.copyfileobj(src, dest)
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Checksum mismatch for {name}")
        if name.endswith(".tar.bz2"):
            with tarfile.open(path) as archive:
                archive.extractall(work, filter="data")
        (Path(work) / target.name).rename(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--cache", type=Path, help="Optional directory of pre-downloaded release archives")
    parser.add_argument(
        "--melo", action="store_true", help="Install the slower 44.1 kHz voice in a separate root"
    )
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=True)
    if args.melo and (args.root / "matcha-icefall-zh-en").exists():
        parser.error("Use a separate directory for the high sample rate voice")
    for asset, digest in (ASSETS | (MELO if args.melo else MATCHA)).items():
        install(args.root, asset, digest, args.cache)


if __name__ == "__main__":
    main()
