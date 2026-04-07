from pathlib import Path

import pytest

from training.train_stage1 import build_train_stage1_parser, validate_train_stage1_args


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
