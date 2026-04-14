from pathlib import Path

import torch

import training.dataset_frontwide_dualmemory as dataset_module
from training.collate_frontwide_dualmemory import frontwide_dualmemory_collate
from training.config_frontwide_dualmemory import FrontwideDualMemoryDataConfig
from training.dataset_frontwide_dualmemory import FrontwideDualMemoryDataset


DATA_ROOT = Path("/scratch/project/prj-02-phai-lab/lulin/longtail/data_10chunk/by_uuid")
UUID_DIR = DATA_ROOT / "d1e703d9-900d-442d-9e95-50b48bf52dfd"


def test_dualmemory_collate_stacks_source_and_target_video_tensors(monkeypatch):
    monkeypatch.setattr(
        dataset_module,
        "render_lidar_depth_clip",
        lambda *, lidar_indices, output_size, **kwargs: torch.zeros(
            len(lidar_indices),
            1,
            output_size[0],
            output_size[1],
        ),
    )

    config = FrontwideDualMemoryDataConfig(
        data_root=DATA_ROOT,
        memory_length=4,
        memory_stride=1,
        target_clip_length=2,
        target_stride=1,
        output_size=(96, 160),
        geometry_output_size=(128, 192),
        fixed_target="front_left",
        max_items=1,
        start_index=0,
    )
    dataset = FrontwideDualMemoryDataset(config=config, uuid_dirs=[UUID_DIR])

    batch = frontwide_dualmemory_collate([dataset[0], dataset[0]])

    assert batch["source_frames"].shape == (2, 4, 3, 96, 160)
    assert batch["source_frames_geometry"].shape == (2, 4, 3, 128, 192)
    assert batch["target_frames"].shape == (2, 2, 3, 96, 160)
    assert batch["target_camera_id"].shape == (2,)
    assert batch["target_camera"] == ["front_left", "front_left"]
    assert batch["target_memory_positions"].shape == (2, 2)
    assert batch["source_depth_gt"].shape == (2, 4, 1, 128, 192)
    assert batch["target_depth_gt"].shape == (2, 2, 1, 128, 192)
    assert batch["target_pose_embedding"].shape == (2, 25)
