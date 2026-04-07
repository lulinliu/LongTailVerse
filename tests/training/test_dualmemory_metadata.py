from pathlib import Path

from training.rig_dualmemory_metadata import build_frontwide_dualmemory_metadata


DATA_ROOT = Path("/scratch/project/prj-02-phai-lab/lulin/longtail/data_10chunk/by_uuid")
UUID_DIR = DATA_ROOT / "d1e703d9-900d-442d-9e95-50b48bf52dfd"


def test_frontwide_dualmemory_metadata_pins_source_and_targets():
    metadata = build_frontwide_dualmemory_metadata(UUID_DIR)

    assert metadata.uuid == UUID_DIR.name
    assert metadata.source.camera_key == "front_wide"
    assert set(metadata.targets) == {"front_left", "front_right"}
    assert metadata.targets["front_left"].camera_name.endswith("camera_cross_left_120fov_undistorted")
    assert metadata.targets["front_right"].camera_name.endswith("camera_cross_right_120fov_undistorted")
