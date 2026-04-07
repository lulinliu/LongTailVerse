from pathlib import Path

from training.rig_parquet import build_stage1_metadata


UUID_DIR = Path(
    "/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid/"
    "86de1c0c-e9cd-44ef-aad2-211c6b8a00da"
)


def test_build_stage1_metadata_prefers_simplecalib_undistorted_paths():
    metadata = build_stage1_metadata(UUID_DIR)

    assert "all_views_undistorted_simplecalib" in str(metadata.source.video_path)
    assert "all_views_undistorted_simplecalib" in str(metadata.targets["cross_left"].video_path)
    assert "all_views_undistorted_simplecalib" in str(metadata.targets["cross_right"].video_path)
    assert "all_views_undistorted_simplecalib" in str(metadata.source.intrinsics_path)
    assert "all_views_undistorted_simplecalib" in str(metadata.source.extrinsics_path)
