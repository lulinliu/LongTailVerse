from training.camera_ids import (
    STAGE1_TARGET_IDS,
    canonical_camera_name,
    camera_name_to_id,
    is_stage1_source_camera,
    is_stage1_target_camera,
)


def test_canonical_stage1_camera_names_and_ids():
    assert canonical_camera_name("camera_front_wide_120fov") == "front"
    assert canonical_camera_name("camera_front_wide_120fov_undistorted") == "front"
    assert canonical_camera_name("camera_cross_left_120fov") == "cross_left"
    assert canonical_camera_name("camera_cross_left_120fov_undistorted") == "cross_left"
    assert canonical_camera_name("camera_cross_right_120fov") == "cross_right"
    assert canonical_camera_name("camera_cross_right_120fov_undistorted") == "cross_right"

    assert camera_name_to_id("cross_left") == 0
    assert camera_name_to_id("cross_right") == 1
    assert STAGE1_TARGET_IDS == {"cross_left": 0, "cross_right": 1}


def test_stage1_source_and_target_validation():
    assert is_stage1_source_camera("camera_front_wide_120fov")
    assert is_stage1_source_camera("front")

    assert is_stage1_target_camera("camera_cross_left_120fov")
    assert is_stage1_target_camera("cross_left")
    assert is_stage1_target_camera("camera_cross_right_120fov_undistorted")
    assert not is_stage1_target_camera("camera_rear_left_70fov")
