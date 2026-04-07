from __future__ import annotations

import json
from pathlib import Path


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()


def _make_uuid_tree(root: Path, uuid: str) -> Path:
    uuid_dir = root / uuid
    _touch(
        uuid_dir
        / "all_views_undistorted_simplecalib/camera/camera_front_wide_120fov_undistorted"
        / f"{uuid}.camera_front_wide_120fov_undistorted.mp4"
    )
    _touch(
        uuid_dir
        / "all_views_undistorted_simplecalib/camera/camera_cross_left_120fov_undistorted"
        / f"{uuid}.camera_cross_left_120fov_undistorted.mp4"
    )
    _touch(
        uuid_dir
        / "all_views_undistorted_simplecalib/camera/camera_cross_right_120fov_undistorted"
        / f"{uuid}.camera_cross_right_120fov_undistorted.mp4"
    )
    _touch(uuid_dir / "calibration/camera_intrinsics/camera_intrinsics.parquet")
    _touch(uuid_dir / "calibration/sensor_extrinsics/sensor_extrinsics.parquet")
    return uuid_dir


def _make_cache_uuid(root: Path, uuid: str) -> None:
    _touch(root / "fullseq_h_576_w_1024" / uuid / "front_depth.pt")


def test_frontwide_view_builder_creates_symlink_task_view(tmp_path: Path):
    by_uuid_root = tmp_path / "by_uuid"
    depth_root = tmp_path / "depthcrafter_cache"
    lidar_root = tmp_path / "lidar_cache"
    output_root = tmp_path / "view"

    for uuid in ("uuid_keep_0", "uuid_keep_1", "uuid_drop_no_depth"):
        _make_uuid_tree(by_uuid_root, uuid)
        _make_cache_uuid(lidar_root, uuid)
    for uuid in ("uuid_keep_0", "uuid_keep_1"):
        _make_cache_uuid(depth_root, uuid)

    _write_json(tmp_path / "allowlist.json", ["uuid_keep_0", "uuid_keep_1", "uuid_drop_no_depth"])

    from training.data_views.build_frontwide_frlr_view import build_frontwide_frlr_view

    summary = build_frontwide_frlr_view(
        by_uuid_root=by_uuid_root,
        depthcrafter_cache_root=depth_root,
        lidar_cache_root=lidar_root,
        output_root=output_root,
        allowlist_json=tmp_path / "allowlist.json",
        train_fraction=0.5,
    )

    assert summary["kept_count"] == 2
    assert summary["dropped_missing_depthcrafter"] == ["uuid_drop_no_depth"]

    by_uuid_view = output_root / "by_uuid"
    depth_view = output_root / "depthcrafter_cache" / "fullseq_h_576_w_1024"
    lidar_view = output_root / "lidar_cache" / "fullseq_h_576_w_1024"

    for uuid in ("uuid_keep_0", "uuid_keep_1"):
        assert (by_uuid_view / uuid).is_symlink()
        assert (depth_view / uuid).is_symlink()
        assert (lidar_view / uuid).is_symlink()

    source_camera = json.loads((output_root / "metadata" / "source_camera.json").read_text())
    target_cameras = json.loads((output_root / "metadata" / "target_cameras.json").read_text())
    train_uuids = json.loads((output_root / "splits" / "train_uuids.json").read_text())
    val_uuids = json.loads((output_root / "splits" / "val_uuids.json").read_text())

    assert source_camera == {"source_camera": "front_wide"}
    assert target_cameras == {"target_cameras": ["front_left", "front_right"]}
    assert sorted(train_uuids + val_uuids) == ["uuid_keep_0", "uuid_keep_1"]
