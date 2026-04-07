from __future__ import annotations

import json
from pathlib import Path


SOURCE_CAMERA = "front_wide"
TARGET_CAMERAS = ["front_left", "front_right"]


def _read_allowlist(path: Path | None) -> list[str] | None:
    if path is None:
        return None
    return list(json.loads(path.read_text(encoding="utf-8")))


def _ensure_symlink(link_path: Path, target_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.exists() or link_path.is_symlink():
        link_path.unlink()
    link_path.symlink_to(target_path)


def _has_depthcrafter_cache(cache_root: Path, uuid: str) -> bool:
    return (cache_root / "fullseq_h_576_w_1024" / uuid / "front_depth.pt").exists()


def _has_lidar_cache(cache_root: Path, uuid: str) -> bool:
    return (cache_root / "fullseq_h_576_w_1024" / uuid / "front_depth.pt").exists()


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build_frontwide_frlr_view(
    *,
    by_uuid_root: Path,
    depthcrafter_cache_root: Path,
    lidar_cache_root: Path,
    output_root: Path,
    allowlist_json: Path | None = None,
    train_fraction: float = 0.9,
) -> dict[str, object]:
    allowlist = _read_allowlist(allowlist_json)
    candidate_uuids = allowlist if allowlist is not None else sorted(path.name for path in by_uuid_root.iterdir() if path.is_dir())

    kept: list[str] = []
    dropped_missing_depthcrafter: list[str] = []
    dropped_missing_lidar: list[str] = []
    dropped_missing_by_uuid: list[str] = []

    for uuid in candidate_uuids:
        uuid_dir = by_uuid_root / uuid
        if not uuid_dir.exists():
            dropped_missing_by_uuid.append(uuid)
            continue
        if not _has_depthcrafter_cache(depthcrafter_cache_root, uuid):
            dropped_missing_depthcrafter.append(uuid)
            continue
        if not _has_lidar_cache(lidar_cache_root, uuid):
            dropped_missing_lidar.append(uuid)
            continue
        kept.append(uuid)

    train_count = int(len(kept) * train_fraction)
    if kept and train_count == 0:
        train_count = 1
    if train_count >= len(kept) and len(kept) > 1:
        train_count = len(kept) - 1

    train_uuids = kept[:train_count]
    val_uuids = kept[train_count:]

    for uuid in kept:
        _ensure_symlink(output_root / "by_uuid" / uuid, by_uuid_root / uuid)
        _ensure_symlink(
            output_root / "depthcrafter_cache" / "fullseq_h_576_w_1024" / uuid,
            depthcrafter_cache_root / "fullseq_h_576_w_1024" / uuid,
        )
        _ensure_symlink(
            output_root / "lidar_cache" / "fullseq_h_576_w_1024" / uuid,
            lidar_cache_root / "fullseq_h_576_w_1024" / uuid,
        )

    _write_json(output_root / "metadata" / "source_camera.json", {"source_camera": SOURCE_CAMERA})
    _write_json(output_root / "metadata" / "target_cameras.json", {"target_cameras": TARGET_CAMERAS})
    _write_json(output_root / "splits" / "train_uuids.json", train_uuids)
    _write_json(output_root / "splits" / "val_uuids.json", val_uuids)

    return {
        "kept_count": len(kept),
        "train_count": len(train_uuids),
        "val_count": len(val_uuids),
        "dropped_missing_by_uuid": dropped_missing_by_uuid,
        "dropped_missing_depthcrafter": dropped_missing_depthcrafter,
        "dropped_missing_lidar": dropped_missing_lidar,
    }
