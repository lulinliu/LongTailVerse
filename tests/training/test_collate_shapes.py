from pathlib import Path

import torch

from training.collate import stage1_rig_collate
from training.config import Stage1RigDataConfig
from training.dataset_rig_stage1 import Stage1RigDataset
from training.lidar_depth_cache import save_lidar_depth_sequence


DATA_ROOT = Path("/scratch/project/prj-02-phai-lab/lulin/longtail/data_10chunk/by_uuid")
UUID_DIR = DATA_ROOT / "d1e703d9-900d-442d-9e95-50b48bf52dfd"


def test_stage1_dataset_and_collator_shapes(tmp_path):
    save_lidar_depth_sequence(
        cache_root=tmp_path / "lidar",
        uuid=UUID_DIR.name,
        output_size=(96, 160),
        source_indices=[0, 1, 2, 3],
        lidar_indices=[0, 1, 2, 3],
        depth_sequence=torch.full((4, 1, 96, 160), 2.0),
    )
    config = Stage1RigDataConfig(
        data_root=DATA_ROOT,
        clip_length=2,
        output_size=(96, 160),
        allowed_targets=("cross_left", "cross_right"),
        fixed_target="cross_left",
        max_items=1,
        start_index=0,
        lidar_cache_root=tmp_path / "lidar",
    )
    dataset = Stage1RigDataset(config=config, uuid_dirs=[UUID_DIR])

    item = dataset[0]
    assert item["source_frames"].shape == (2, 3, 96, 160)
    assert item["target_frames"].shape == (2, 3, 96, 160)
    assert item["source_depth"].shape == (2, 1, 96, 160)
    assert item["warp_render"].shape == (2, 3, 96, 160)
    assert item["warp_mask"].shape == (2, 1, 96, 160)
    assert item["target_camera_id"] == 0

    batch = stage1_rig_collate([item, item])
    assert batch["source_frames"].shape == (2, 2, 3, 96, 160)
    assert batch["target_frames"].shape == (2, 2, 3, 96, 160)
    assert batch["source_depth"].shape == (2, 2, 1, 96, 160)
    assert batch["warp_render"].shape == (2, 2, 3, 96, 160)
    assert batch["warp_mask"].shape == (2, 2, 1, 96, 160)
    assert batch["target_camera_id"].shape == (2,)
