from __future__ import annotations

import json
from pathlib import Path


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def _make_uuid_tree(root: Path, uuid: str) -> None:
    _touch(
        root
        / uuid
        / "all_views_undistorted_simplecalib/camera/camera_front_wide_120fov_undistorted"
        / f"{uuid}.camera_front_wide_120fov_undistorted.mp4"
    )


def _make_depth_cache(by_uuid_root: Path, uuid: str, size: tuple[int, int]) -> None:
    height, width = size
    _touch(by_uuid_root / uuid / "depthcrafter_cache" / f"fullseq_h_{height}_w_{width}" / "front_depth.pt")


def test_rgb_only_cached_subset_view_builder_creates_symlink_view(tmp_path: Path):
    by_uuid_root = tmp_path / "by_uuid"
    output_root = tmp_path / "view"

    for uuid in ("uuid_keep_0", "uuid_keep_1", "uuid_drop_no_cache", "uuid_drop_no_dir"):
        if uuid != "uuid_drop_no_dir":
            _make_uuid_tree(by_uuid_root, uuid)
    for uuid in ("uuid_keep_0", "uuid_keep_1"):
        _make_depth_cache(by_uuid_root, uuid, (384, 672))

    _write_json(
        tmp_path / "allowlist.json",
        ["uuid_keep_0", "uuid_keep_1", "uuid_drop_no_cache", "uuid_drop_no_dir"],
    )

    from training.data_views.build_rgb_only_cached_subset_view import build_rgb_only_cached_subset_view

    summary = build_rgb_only_cached_subset_view(
        by_uuid_root=by_uuid_root,
        output_root=output_root,
        output_size=(384, 672),
        allowlist_json=tmp_path / "allowlist.json",
        train_fraction=0.5,
    )

    assert summary["kept_count"] == 2
    assert summary["dropped_missing_cache"] == ["uuid_drop_no_cache"]
    assert summary["dropped_missing_by_uuid"] == ["uuid_drop_no_dir"]

    by_uuid_view = output_root / "by_uuid"
    for uuid in ("uuid_keep_0", "uuid_keep_1"):
        assert (by_uuid_view / uuid).is_symlink()

    kept = json.loads((output_root / "intersection_uuids.json").read_text())
    train_uuids = json.loads((output_root / "splits" / "train_uuids.json").read_text())
    val_uuids = json.loads((output_root / "splits" / "val_uuids.json").read_text())
    metadata = json.loads((output_root / "metadata" / "view_config.json").read_text())

    assert kept == ["uuid_keep_0", "uuid_keep_1"]
    assert sorted(train_uuids + val_uuids) == kept
    assert metadata["output_size"] == [384, 672]
