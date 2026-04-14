from pathlib import Path

import pytest
import torch

from training.collate import stage1_rig_collate
from training.config import Stage1RigDataConfig
from training.dataset_rig_stage1 import Stage1RigDataset
from training.depthcrafter_cache import save_depthcrafter_depth_sequence
from training.lidar_depth_cache import save_lidar_depth_sequence


DATA_ROOT = Path("/scratch/project/prj-02-phai-lab/lulin/longtail/data_10chunk/by_uuid")
UUID_DIR = DATA_ROOT / "d1e703d9-900d-442d-9e95-50b48bf52dfd"


def test_stage1_dataset_exposes_prior_source_for_default_lidar_mode(tmp_path):
    cached_depth = torch.full((4, 1, 96, 160), 2.0)
    tmp_cache_root = tmp_path / "lidar"
    config = Stage1RigDataConfig(
        data_root=DATA_ROOT,
        clip_length=2,
        output_size=(96, 160),
        fixed_target="cross_left",
        max_items=1,
        start_index=0,
        lidar_cache_root=tmp_cache_root,
    )
    save_lidar_depth_sequence(
        cache_root=tmp_cache_root,
        uuid=UUID_DIR.name,
        output_size=(96, 160),
        source_indices=[0, 1, 2, 3],
        lidar_indices=[0, 1, 2, 3],
        depth_sequence=cached_depth,
    )
    dataset = Stage1RigDataset(config=config, uuid_dirs=[UUID_DIR])

    item = dataset[0]

    assert "prior_source" in item
    assert item["prior_source"] == "lidar"


def test_stage1_collate_preserves_prior_source_strings(tmp_path):
    cached_depth = torch.full((4, 1, 96, 160), 2.0)
    tmp_cache_root = tmp_path / "lidar"
    config = Stage1RigDataConfig(
        data_root=DATA_ROOT,
        clip_length=2,
        output_size=(96, 160),
        fixed_target="cross_left",
        max_items=1,
        start_index=0,
        lidar_cache_root=tmp_cache_root,
    )
    save_lidar_depth_sequence(
        cache_root=tmp_cache_root,
        uuid=UUID_DIR.name,
        output_size=(96, 160),
        source_indices=[0, 1, 2, 3],
        lidar_indices=[0, 1, 2, 3],
        depth_sequence=cached_depth,
    )
    dataset = Stage1RigDataset(config=config, uuid_dirs=[UUID_DIR])

    item = dataset[0]
    batch = stage1_rig_collate([item, item])

    assert batch["prior_source"] == ["lidar", "lidar"]


def test_stage1_dataset_depthcrafter_mode_requires_cache_root():
    config = Stage1RigDataConfig(
        data_root=DATA_ROOT,
        clip_length=2,
        output_size=(96, 160),
        fixed_target="cross_left",
        max_items=1,
        prior_mode="depthcrafter",
        lidar_cache_root=Path("/tmp"),
        depthcrafter_cache_root=None,
    )
    dataset = Stage1RigDataset(config=config, uuid_dirs=[UUID_DIR])

    with pytest.raises(ValueError, match="depthcrafter_cache_root"):
        dataset[0]


def test_stage1_dataset_depthcrafter_mode_requires_cached_depth(tmp_path):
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
        fixed_target="cross_left",
        max_items=1,
        prior_mode="depthcrafter",
        lidar_cache_root=tmp_path / "lidar",
        depthcrafter_cache_root=tmp_path,
    )
    dataset = Stage1RigDataset(config=config, uuid_dirs=[UUID_DIR])

    with pytest.raises(FileNotFoundError, match=UUID_DIR.name):
        dataset[0]


def test_stage1_dataset_loads_cached_depthcrafter_depth(tmp_path):
    cached_depth = torch.arange(4 * 1 * 96 * 160, dtype=torch.float32).reshape(4, 1, 96, 160)
    save_depthcrafter_depth_sequence(
        cache_root=tmp_path / "depthcrafter",
        uuid=UUID_DIR.name,
        output_size=(96, 160),
        source_indices=[0, 1, 2, 3],
        depth_sequence=cached_depth,
    )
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
        fixed_target="cross_left",
        max_items=1,
        start_index=1,
        prior_mode="depthcrafter",
        lidar_cache_root=tmp_path / "lidar",
        depthcrafter_cache_root=tmp_path / "depthcrafter",
    )
    dataset = Stage1RigDataset(config=config, uuid_dirs=[UUID_DIR])

    item = dataset[0]

    assert item["prior_source"] == "depthcrafter"
    assert item["source_indices"] == [1, 2]
    assert torch.equal(item["source_depth"], cached_depth.half().float()[1:3])
    assert item["warp_render"].shape == (2, 3, 96, 160)
    assert item["warp_mask"].shape == (2, 1, 96, 160)


def test_stage1_dataset_mixed_mode_can_force_depthcrafter_prior(tmp_path):
    cached_depth = torch.full((4, 1, 96, 160), 5.0)
    save_depthcrafter_depth_sequence(
        cache_root=tmp_path / "depthcrafter",
        uuid=UUID_DIR.name,
        output_size=(96, 160),
        source_indices=[0, 1, 2, 3],
        depth_sequence=cached_depth,
    )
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
        fixed_target="cross_left",
        max_items=1,
        prior_mode="mixed",
        start_index=0,
        lidar_cache_root=tmp_path / "lidar",
        depthcrafter_cache_root=tmp_path / "depthcrafter",
        depthcrafter_prior_prob=1.0,
    )
    dataset = Stage1RigDataset(config=config, uuid_dirs=[UUID_DIR])

    item = dataset[0]

    assert item["prior_source"] == "depthcrafter"
    assert torch.equal(item["source_depth"], cached_depth[:2])
