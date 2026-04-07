from pathlib import Path

from training.config_frontwide_dualmemory import FrontwideDualMemoryDataConfig
from training.dataset_frontwide_dualmemory import FrontwideDualMemoryDataset


DATA_ROOT = Path("/scratch/project/prj-02-phai-lab/lulin/longtail/data_10chunk/by_uuid")
UUID_DIR = DATA_ROOT / "d1e703d9-900d-442d-9e95-50b48bf52dfd"


def test_dualmemory_dataset_samples_long_source_window_and_short_target_clip():
    config = FrontwideDualMemoryDataConfig(
        data_root=DATA_ROOT,
        memory_length=4,
        memory_stride=1,
        target_clip_length=2,
        target_stride=1,
        output_size=(96, 160),
        fixed_target="front_left",
        max_items=1,
        start_index=0,
    )
    dataset = FrontwideDualMemoryDataset(config=config, uuid_dirs=[UUID_DIR])

    item = dataset[0]

    assert item["target_camera"] == "front_left"
    assert item["source_frames"].shape == (4, 3, 96, 160)
    assert item["target_frames"].shape == (2, 3, 96, 160)
    assert item["source_indices"] == [0, 1, 2, 3]
    assert item["target_source_indices"] == [1, 2]
    assert len(item["target_indices"]) == 2
    assert item["target_camera_id"] == 0
    assert item["source_depth_gt"].shape == (4, 1, 96, 160)
    assert item["target_depth_gt"].shape == (2, 1, 96, 160)
    assert item["target_pose_embedding"].shape == (25,)
