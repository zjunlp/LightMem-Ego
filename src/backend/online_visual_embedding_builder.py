from __future__ import annotations

import argparse
import json
import pickle
import shutil
from uuid import uuid4
from pathlib import Path
from typing import Any

import numpy as np

from online_preprocess.io_utils import read_json, utc_now_iso, write_json, write_json_atomic
from online_memory_edit.lock import session_memory_mutation_lock
from online_memory_incremental.append_log import MemoryAppendLog, READY_STATUSES
from online_memory_incremental.component_versions import reconcile_component_versions
from online_visual.visual_index import append_visual_index, save_visual_index
from online_visual.visual_items import build_visual_items, read_visual_items, write_visual_items
from online_visual.vlm2vec_runtime import VLM2VecRuntime, get_global_vlm2vec_runtime, l2_normalize


PROJECT_ROOT = Path(__file__).resolve().parent


def _relative(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def _update_status_outputs(session_dir: Path, visual_ready: bool) -> None:
    status_path = session_dir / "status.json"
    status = read_json(status_path, default={})
    if not isinstance(status, dict):
        status = {}
    outputs = dict(status.get("outputs", {}) or {})
    outputs["visual_embedding_ready"] = visual_ready
    status.update({
        "updated_at": utc_now_iso(),
        "outputs": outputs,
    })
    if visual_ready:
        status["visual_stage"] = "visual_embedding_ready"
        stage = str(status.get("stage") or "")
        if status.get("status") not in {"failed", "partial"} and not stage.startswith("memory_incremental_"):
            if stage != "memory_ready":
                status["stage"] = "visual_embedding_ready"
            status["progress"] = max(int(status.get("progress") or 0), 100)
    write_json_atomic(status_path, status)


def _write_failure_config(memory_config_path: Path, error: str) -> None:
    with session_memory_mutation_lock(memory_config_path.parent.parent):
        config = read_json(memory_config_path, default={})
        config.setdefault("visual_embedding_ready", False)
        config["visual_embedding_error"] = error
        config["visual_updated_at"] = utc_now_iso()
        write_json_atomic(memory_config_path, config)


def _write_visual_checkpoint(
    *,
    session_dir: Path,
    visual_root: Path,
    visual_version: int,
    index_backend: str,
    item_count: int,
) -> str:
    checkpoint_root = session_dir / "em2mem" / "incremental" / "visual" / "checkpoints"
    target = checkpoint_root / f"v{visual_version:06d}_{uuid4().hex}"
    checkpoint_dir = checkpoint_root / f".{target.name}.tmp"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    copied: dict[str, str] = {}
    for name in ("visual.faiss", "visual_embeddings.pkl", "visual_id_mapping.json", "visual_items.jsonl"):
        src = visual_root / name
        if src.exists():
            dst = checkpoint_dir / name
            shutil.copy2(src, dst)
            copied[name] = (target / name).relative_to(session_dir).as_posix()
    write_json(
        checkpoint_dir / "checkpoint_meta.json",
        {
            "session_id": session_dir.name,
            "visual_version": visual_version,
            "index_backend": index_backend,
            "item_count": item_count,
            "files": copied,
            "created_at": utc_now_iso(),
        },
    )
    checkpoint_dir.replace(target)
    return target.relative_to(session_dir).as_posix()


def build_visual_embeddings(
    session_id: str,
    sessions_root: Path,
    backend: str = "vlm2vec",
    force: bool = False,
    limit_items: int | None = None,
    batch_size: int = 8,
    normalize: bool = True,
    dry_run: bool = False,
    verbose: bool = False,
) -> Path:
    session_dir = sessions_root / session_id
    memory_config_path = session_dir / "em2mem" / "memory_config.json"
    config = read_json(memory_config_path, default={})
    if not isinstance(config, dict):
        config = {}
    configured_evidence = config.get("evidence_path") or config.get("mst_evidence_path")
    evidence_path = session_dir / str(configured_evidence) if configured_evidence else session_dir / "evidence" / "session_evidence.json"
    if not evidence_path.exists() and (session_dir / "evidence" / "mst_session_evidence.json").exists():
        evidence_path = session_dir / "evidence" / "mst_session_evidence.json"
    if not evidence_path.exists():
        raise FileNotFoundError(f"Missing evidence file for session {session_id}: {evidence_path}")
    if not memory_config_path.exists():
        raise FileNotFoundError(f"Missing em2mem/memory_config.json for session {session_id}")

    visual_root = session_dir / "em2mem" / "visual"
    mapping_path = visual_root / "visual_id_mapping.json"
    embeddings_path = visual_root / "visual_embeddings.pkl"
    faiss_path = visual_root / "visual.faiss"

    if dry_run:
        items = build_visual_items(session_dir=session_dir, limit_items=limit_items, evidence_path=evidence_path)
        if verbose:
            print(f"dry-run ok: session={session_id} visual_items={len(items)} visual_root={visual_root}")
        return visual_root

    if embeddings_path.exists() and faiss_path.exists() and mapping_path.exists() and not force:
        if verbose:
            print(f"visual index already exists: {visual_root}")
        return visual_root

    visual_root.mkdir(parents=True, exist_ok=True)
    items = build_visual_items(session_dir=session_dir, limit_items=limit_items, evidence_path=evidence_path)
    if not items:
        error = "No keyframes found in session_evidence.json"
        _write_failure_config(memory_config_path, error)
        raise RuntimeError(error)

    image_paths = []
    valid_items = []
    for item in items:
        image_path = session_dir / str(item["image_path"])
        if image_path.exists():
            image_paths.append(str(image_path))
            valid_items.append(item)
        elif verbose:
            print(f"skip missing image: {image_path}")
    if not image_paths:
        error = "No existing keyframe image files found"
        _write_failure_config(memory_config_path, error)
        raise RuntimeError(error)

    try:
        runtime = get_global_vlm2vec_runtime(backend=backend, batch_size=batch_size, normalize=normalize)
        embeddings = runtime.encode_images(image_paths)
        embeddings = np.asarray(embeddings, dtype="float32")
        if normalize:
            embeddings = l2_normalize(embeddings)
        with session_memory_mutation_lock(session_dir):
            current = read_json(memory_config_path)
            if (current.get("visual_checkpoint_path") != config.get("visual_checkpoint_path")
                    or current.get("latest_visual_ready_version") != config.get("latest_visual_ready_version")):
                # An append or edit already published a newer index while we encoded.
                return visual_root
            previous = int(current.get("latest_visual_ready_version") or current.get("visual_version") or 0)
            version = max(previous, int(config.get("memory_version") or previous + 1))
            _store_visual_index(visual_root, current, valid_items, embeddings, runtime, normalize)
            _publish_visual_version(session_dir, current, version)
    except Exception as exc:
        _write_failure_config(memory_config_path, str(exc))
        raise
    if verbose:
        print(f"visual index built: items={len(valid_items)} dim={embeddings.shape[1]} backend={current['visual_index_backend']}")
    return visual_root


def _store_visual_index(
    visual_root: Path,
    config: dict[str, Any],
    items: list[dict[str, Any]],
    embeddings: np.ndarray,
    runtime: VLM2VecRuntime,
    normalize: bool,
    existing_items: list[dict[str, Any]] | None = None,
) -> None:
    """Write the visual component while holding the session mutation lock."""
    session_dir = visual_root.parent.parent
    items_path = visual_root / "visual_items.jsonl"
    mapping_path = visual_root / "visual_id_mapping.json"
    embeddings_path = visual_root / "visual_embeddings.pkl"
    faiss_path = visual_root / "visual.faiss"
    if existing_items:
        with embeddings_path.open("rb") as f:
            payload = pickle.load(f)
        if payload.get("backend") != runtime.backend and "mock" in (payload.get("backend"), runtime.backend):
            raise ValueError("Cannot mix mock and model embeddings; rebuild the visual index")
        old_embeddings = np.asarray(payload["embeddings"], dtype="float32")
        if old_embeddings.shape != (len(existing_items), embeddings.shape[1]):
            raise ValueError("Visual index rows or dimensions changed; rebuild the visual index")
        index_backend = append_visual_index(faiss_path, old_embeddings, embeddings)
        items = existing_items + items
        embeddings = np.concatenate([old_embeddings, embeddings], axis=0)
    else:
        index_backend = save_visual_index(faiss_path, embeddings)
    write_visual_items(items_path, items)
    mapping = {
        "index_backend": index_backend,
        "row_to_visual_id": {str(i): item["visual_id"] for i, item in enumerate(items)},
        "visual_id_to_row": {item["visual_id"]: i for i, item in enumerate(items)},
        "visual_id_to_item": {item["visual_id"]: item for item in items},
    }
    write_json(mapping_path, mapping)

    payload = {
        "model": runtime.model_path,
        "backend": runtime.backend,
        "dim": int(embeddings.shape[1]),
        "normalized": bool(normalize),
        "items": [{"visual_id": item["visual_id"], "embedding_index": i} for i, item in enumerate(items)],
        "embeddings": embeddings,
    }
    with embeddings_path.open("wb") as f:
        pickle.dump(payload, f)

    config.update({
        "visual_embedding_ready": True,
        "visual_embedding_error": None,
        "visual_root": _relative(visual_root, session_dir),
        "visual_items_path": _relative(items_path, session_dir),
        "visual_id_mapping_path": _relative(mapping_path, session_dir),
        "visual_embedding_path": _relative(embeddings_path, session_dir),
        "visual_faiss_path": _relative(faiss_path, session_dir),
        "visual_embedding_model": runtime.model_path,
        "visual_embedding_backend": runtime.backend,
        "visual_index_backend": index_backend,
        "visual_embedding_dim": int(embeddings.shape[1]),
        "visual_item_count": len(items),
    })
    config.setdefault("visual_created_at", utc_now_iso())


def _publish_visual_version(session_dir: Path, config: dict[str, Any], version: int) -> None:
    """Merge only visual fields into the locked, current memory generation."""
    fast = int(config.get("latest_fast_ready_version") or config.get("latest_ready_memory_version")
               or config.get("memory_version") or 0)
    behind = version < fast
    readiness = dict(config.get("readiness") or {})
    readiness["visual_ready"] = not behind
    readiness["long_term_full_ready"] = bool(
        not behind and readiness.get("graph_ready") and readiness.get("semantic_ready")
    )
    config.update(
        visual_checkpoint_path=_write_visual_checkpoint(
            session_dir=session_dir, visual_root=session_dir / "em2mem" / "visual",
            visual_version=version, index_backend=config["visual_index_backend"],
            item_count=config["visual_item_count"],
        ),
        visual_updated_at=utc_now_iso(),
        visual_version=version,
        latest_visual_ready_version=version,
        visual_lagging=behind,
        lag={**(config.get("lag") or {}), "visual_lagging": behind, "visual_lag_versions": max(0, fast - version)},
        readiness=readiness,
        long_term_full_ready=readiness["long_term_full_ready"],
        building_versions={**(config.get("building_versions") or {}), "visual": fast if behind else None},
    )
    write_json_atomic(session_dir / "em2mem" / "memory_config.json", config)
    reconcile_component_versions(session_dir)
    if not behind:
        _update_status_outputs(session_dir, visual_ready=True)


def append_visual_embeddings(
    session_id: str,
    sessions_root: Path,
    keyframe_paths: list[str] | None = None,
    episode_ids: list[str] | None = None,
    target_visual_version: int | None = None,
    backend: str = "vlm2vec",
    batch_size: int = 8,
    normalize: bool = True,
    verbose: bool = False,
) -> Path:
    session_dir = sessions_root / session_id
    memory_config_path = session_dir / "em2mem" / "memory_config.json"
    config = read_json(memory_config_path, default={})
    if not isinstance(config, dict):
        config = {}
    evidence_path = session_dir / str(config.get("evidence_path") or config.get("mst_evidence_path") or "evidence/mst_session_evidence.json")
    if not evidence_path.exists():
        raise FileNotFoundError(f"Missing evidence file for visual append: {evidence_path}")

    visual_root = session_dir / "em2mem" / "visual"
    items_path = visual_root / "visual_items.jsonl"
    append_log_path = session_dir / "em2mem" / "incremental" / "visual" / "visual_append_log.jsonl"
    visual_root.mkdir(parents=True, exist_ok=True)
    append_log_path.parent.mkdir(parents=True, exist_ok=True)

    with session_memory_mutation_lock(session_dir):
        existing_paths = {item["image_path"] for item in read_visual_items(items_path)}
    wanted_paths = {str(p) for p in (keyframe_paths or []) if str(p).strip()}
    candidates = build_visual_items(session_dir=session_dir, evidence_path=evidence_path)
    new_items = [
        item for item in candidates if item["image_path"] not in existing_paths
        and (not wanted_paths or item["image_path"] in wanted_paths)
    ]
    valid_items = [item for item in new_items if (session_dir / item["image_path"]).is_file()]
    if new_items and not valid_items:
        raise RuntimeError("visual append found no existing new keyframe image files")

    # Encoding can overlap newer memory appends. Do not hold the session lock
    # during model inference or publish the config read before inference.
    if valid_items:
        runtime = get_global_vlm2vec_runtime(backend=backend, batch_size=batch_size, normalize=normalize)
        image_paths = [str(session_dir / item["image_path"]) for item in valid_items]
        embeddings = np.asarray(runtime.encode_images(image_paths), dtype="float32")
        if normalize:
            embeddings = l2_normalize(embeddings)

    with session_memory_mutation_lock(session_dir):
        config = read_json(memory_config_path, default={})
        previous = int(config.get("latest_visual_ready_version") or config.get("visual_version") or 0)
        # Another visual task may have committed some of the same images.
        existing_items = read_visual_items(items_path)
        indexed = {item["image_path"] for item in existing_items}
        keep = [i for i, item in enumerate(valid_items) if item["image_path"] not in indexed]
        target = int(target_visual_version or previous + bool(keep))
        if target < previous:
            # Deltas can arrive out of order. Merge missing frames only if they
            # still belong to the active evidence, keeping the newer version.
            if not keep or config.get("em2mem_update_mode") != "incremental_append":
                return visual_root
            active = {item["image_path"] for item in build_visual_items(session_dir, evidence_path=evidence_path)}
            keep = [i for i in keep if valid_items[i]["image_path"] in active]
            if not keep:
                return visual_root
        version = max(previous, target)
        if keep:
            _store_visual_index(visual_root, config, [valid_items[i] for i in keep],
                                embeddings[keep], runtime, normalize, existing_items)
        covered = bool(keep or (existing_items and config.get("visual_embedding_ready")
                                and (not wanted_paths or wanted_paths <= indexed)))
        if keep or (covered and version > previous):
            _publish_visual_version(session_dir, config, version)

        with append_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "session_id": session_id,
                "episode_ids": episode_ids or [],
                "target_visual_version": target_visual_version,
                "status": "appended" if keep else "skipped_no_new_images",
                "new_item_count": len(keep),
                "total_item_count": len(existing_items) + len(keep),
                "updated_at": utc_now_iso(),
            }, ensure_ascii=False) + "\n")
        if covered:
            _append_memory_visual_ready(session_dir, episode_ids or [], target)
    if verbose:
        print(f"visual append done: new_items={len(keep)} total={len(existing_items) + len(keep)} version={version}")
    return visual_root


def _append_memory_visual_ready(session_dir: Path, episode_ids: list[str], visual_version: int) -> None:
    if not episode_ids:
        return
    root = session_dir / "em2mem" / "incremental"
    log = MemoryAppendLog(root / "memory_append_log.jsonl")
    latest = log.latest_by_episode()
    with log.path.open("a", encoding="utf-8") as f:
        for episode_id in episode_ids:
            entry = latest.get(str(episode_id), {})
            fast_version = int(entry.get("fast_memory_version") or 0)
            if entry.get("status") not in READY_STATUSES or fast_version > visual_version:
                continue
            if int(entry.get("visual_version") or 0) >= visual_version:
                continue
            # Only the memory worker can certify graph and semantic completion.
            # Keep its version, error and pending state available to repair.
            updated = {**entry, "visual_version": visual_version, "updated_at": utc_now_iso()}
            if (entry["status"] == "appended_fast" and fast_version
                    and int(entry.get("graph_version") or 0) >= fast_version
                    and int(entry.get("semantic_memory_version") or 0) >= fast_version):
                updated["status"] = "fully_ready"
            f.write(json.dumps(updated, ensure_ascii=False) + "\n")
    log.write_state(root / "append_state.json", session_dir.name)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build online visual embedding index from session keyframes.")
    parser.add_argument("--session-id", required=True)
    parser.add_argument("--sessions-root", default="online_sessions")
    parser.add_argument("--backend", default=None, choices=["vlm2vec", "mock"])
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--limit-items", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--normalize", action="store_true", default=True)
    parser.add_argument("--no-normalize", dest="normalize", action="store_false")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    backend = args.backend or "vlm2vec"
    build_visual_embeddings(
        session_id=args.session_id,
        sessions_root=Path(args.sessions_root),
        backend=backend,
        force=args.force,
        limit_items=args.limit_items,
        batch_size=args.batch_size,
        normalize=args.normalize,
        dry_run=args.dry_run,
        verbose=args.verbose,
    )


if __name__ == "__main__":
    main()
