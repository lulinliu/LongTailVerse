from pathlib import Path

from training.geometry_rig import (
    build_warp_and_mask,
    render_lidar_depth_clip,
    select_aligned_frame_triplets,
)
from training.rig_parquet import build_stage1_metadata


UUID_DIR = Path(
    "/scratch/project/prj-02-phai-lab/lulin/longtail/data_10chunk/by_uuid/"
    "d1e703d9-900d-442d-9e95-50b48bf52dfd"
)


def test_geometry_helpers_return_stage1_shape_contracts():
    metadata = build_stage1_metadata(UUID_DIR)

    frame_triplets = select_aligned_frame_triplets(
        metadata=metadata,
        target_camera_key="cross_left",
        clip_length=2,
    )
    assert len(frame_triplets.source_indices) == 2
    assert len(frame_triplets.target_indices) == 2
    assert len(frame_triplets.lidar_indices) == 2

    depth_clip = render_lidar_depth_clip(
        uuid_dir=UUID_DIR,
        camera_name="camera_front_wide_120fov",
        lidar_indices=frame_triplets.lidar_indices,
        output_size=(96, 160),
    )
    assert depth_clip.shape == (2, 1, 96, 160)

    warp_render, warp_mask = build_warp_and_mask(
        metadata=metadata,
        target_camera_key="cross_left",
        source_indices=frame_triplets.source_indices,
        lidar_indices=frame_triplets.lidar_indices,
        output_size=(96, 160),
    )
    assert warp_render.shape == (2, 3, 96, 160)
    assert warp_mask.shape == (2, 1, 96, 160)
