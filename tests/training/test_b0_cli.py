from pathlib import Path
import sys
import types

import pytest
from torch.utils.data import DistributedSampler, RandomSampler

sys.modules.setdefault("DracoPy", types.SimpleNamespace())

from training.distributed import DistributedState
from training.train_stage1 import (
    _build_dataset_dataloader,
    build_train_stage1_parser,
    validate_train_stage1_args,
)


def test_train_stage1_parser_accepts_b0_prior_flags(tmp_path):
    parser = build_train_stage1_parser()

    args = parser.parse_args(
        [
            "--data-root",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "run"),
            "--prior-mode",
            "mixed",
            "--lidar-cache-root",
            str(tmp_path / "lidar-cache"),
            "--depthcrafter-cache-root",
            str(tmp_path / "cache"),
            "--depthcrafter-prior-prob",
            "0.3",
            "--num-steps",
            "0",
            "--max-items",
            "0",
        ]
    )

    assert args.prior_mode == "mixed"
    assert args.lidar_cache_root == tmp_path / "lidar-cache"
    assert args.depthcrafter_cache_root == tmp_path / "cache"
    assert args.depthcrafter_prior_prob == 0.3


def test_train_stage1_validation_requires_lidar_cache_root_for_lidar_mode(tmp_path):
    parser = build_train_stage1_parser()
    args = parser.parse_args(
        [
            "--data-root",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "run"),
            "--prior-mode",
            "lidar",
            "--num-steps",
            "0",
            "--max-items",
            "0",
        ]
    )

    with pytest.raises(ValueError, match="lidar_cache_root"):
        validate_train_stage1_args(args)


def test_train_stage1_validation_requires_depthcrafter_cache_root(tmp_path):
    parser = build_train_stage1_parser()
    args = parser.parse_args(
        [
            "--data-root",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "run"),
            "--prior-mode",
            "depthcrafter",
            "--lidar-cache-root",
            str(tmp_path / "lidar-cache"),
            "--num-steps",
            "0",
            "--max-items",
            "0",
        ]
    )

    with pytest.raises(ValueError, match="depthcrafter_cache_root"):
        validate_train_stage1_args(args)


def test_train_stage1_validation_rejects_invalid_mixed_probability(tmp_path):
    parser = build_train_stage1_parser()
    args = parser.parse_args(
        [
            "--data-root",
            str(tmp_path),
            "--output-dir",
            str(tmp_path / "run"),
            "--prior-mode",
            "mixed",
            "--lidar-cache-root",
            str(tmp_path / "lidar-cache"),
            "--depthcrafter-cache-root",
            str(tmp_path / "cache"),
            "--depthcrafter-prior-prob",
            "1.2",
            "--num-steps",
            "0",
            "--max-items",
            "0",
        ]
    )

    with pytest.raises(ValueError, match="depthcrafter_prior_prob"):
        validate_train_stage1_args(args)


def test_build_stage1_dataloader_enables_random_sampling_without_ddp():
    parser = build_train_stage1_parser()
    args = parser.parse_args(
        [
            "--output-dir",
            "/tmp/out",
            "--data-root",
            "/scratch/project/prj-02-phai-lab/lulin/longtail/data_10chunk/by_uuid",
            "--max-items",
            "1",
            "--clip-length",
            "2",
            "--height",
            "96",
            "--width",
            "160",
        ]
    )

    dataloader = _build_dataset_dataloader(
        args,
        DistributedState(enabled=False, rank=0, world_size=1, local_rank=0),
    )

    assert isinstance(dataloader.sampler, RandomSampler)


def test_build_stage1_dataloader_enables_shuffle_on_distributed_sampler():
    parser = build_train_stage1_parser()
    args = parser.parse_args(
        [
            "--output-dir",
            "/tmp/out",
            "--data-root",
            "/scratch/project/prj-02-phai-lab/lulin/longtail/data_10chunk/by_uuid",
            "--max-items",
            "1",
            "--clip-length",
            "2",
            "--height",
            "96",
            "--width",
            "160",
        ]
    )

    dataloader = _build_dataset_dataloader(
        args,
        DistributedState(enabled=True, rank=0, world_size=2, local_rank=0),
    )

    assert isinstance(dataloader.sampler, DistributedSampler)
    assert dataloader.sampler.shuffle is True
