from pathlib import Path

from training.rig_parquet import build_stage1_metadata, discover_uuid_dirs


DATA_ROOT = Path("/scratch/project/prj-02-phai-lab/lulin/longtail/data_10chunk/by_uuid")
UUID_DIR = DATA_ROOT / "d1e703d9-900d-442d-9e95-50b48bf52dfd"


def test_can_discover_uuid_and_build_stage1_metadata():
    uuid_dirs = discover_uuid_dirs(DATA_ROOT)
    assert uuid_dirs, "expected at least one uuid directory"

    metadata = build_stage1_metadata(UUID_DIR)

    assert metadata.uuid == UUID_DIR.name
    assert metadata.source.camera_key == "front"
    assert metadata.source.video_path.exists()
    assert metadata.source.timestamps_path.exists()
    assert metadata.source.intrinsics_path.exists()
    assert metadata.source.extrinsics_path.exists()
    assert str(metadata.source.video_path).startswith(str(UUID_DIR / "all_views_undistorted_smoke"))
    assert "all_views_undistorted_smoke/calibration" not in str(metadata.source.intrinsics_path)
    assert "all_views_undistorted_smoke/calibration" not in str(metadata.source.extrinsics_path)

    assert set(metadata.targets) == {"cross_left", "cross_right"}
    for camera_key, target in metadata.targets.items():
        assert target.camera_key == camera_key
        assert target.video_path.exists()
        assert target.timestamps_path.exists()
        assert target.intrinsics_path.exists()
        assert target.extrinsics_path.exists()
        assert str(target.video_path).startswith(str(UUID_DIR / "all_views_undistorted_smoke"))
        assert str(target.intrinsics_path).startswith(str(UUID_DIR / "calibration"))
        assert str(target.extrinsics_path).startswith(str(UUID_DIR / "calibration"))
