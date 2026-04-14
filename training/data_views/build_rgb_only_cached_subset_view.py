from __future__ import annotations

import json
from pathlib import Path


def _read_allowlist(path: Path | None) -> list[str] | None:
    if path is None:
        return None
    return list(json.loads(path.read_text(encoding="utf-8")))


def _ensure_symlink(link_path: Path, target_path: Path) -> None:
    link_path.parent.mkdir(parents=True, exist_ok=True)
    if link_path.exists() or link_path.is_symlink():
        link_path.unlink()
    link_path.symlink_to(target_path)


def _has_uuid_scoped_depth_cache(by_uuid_root: Path, uuid: str, output_size: tuple[int, int]) -> bool:
    height, width = output_size
    return (by_uuid_root / uuid / "depthcrafter_cache" / f"fullseq_h_{height}_w_{width}" / "front_depth.pt").exists()


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def build_rgb_only_cached_subset_view(
    *,
    by_uuid_root: Path,
    output_root: Path,
    output_size: tuple[int, int],
    allowlist_json: Path | None = None,
    train_fraction: float = 0.9,
) -> dict[str, object]:
    allowlist = _read_allowlist(allowlist_json)
    candidate_uuids = allowlist if allowlist is not None else sorted(path.name for path in by_uuid_root.iterdir() if path.is_dir())

    kept: list[str] = []
    dropped_missing_by_uuid: list[str] = []
    dropped_missing_cache: list[str] = []

    for uuid in candidate_uuids:
        uuid_dir = by_uuid_root / uuid
        if not uuid_dir.exists():
            dropped_missing_by_uuid.append(uuid)
            continue
        if not _has_uuid_scoped_depth_cache(by_uuid_root, uuid, output_size):
            dropped_missing_cache.append(uuid)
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

    _write_json(output_root / "intersection_uuids.json", kept)
    _write_json(output_root / "splits" / "train_uuids.json", train_uuids)
    _write_json(output_root / "splits" / "val_uuids.json", val_uuids)
    _write_json(
        output_root / "metadata" / "view_config.json",
        {
            "output_size": list(output_size),
            "kept_count": len(kept),
            "train_count": len(train_uuids),
            "val_count": len(val_uuids),
        },
    )

    return {
        "kept_count": len(kept),
        "train_count": len(train_uuids),
        "val_count": len(val_uuids),
        "dropped_missing_by_uuid": dropped_missing_by_uuid,
        "dropped_missing_cache": dropped_missing_cache,
    }
