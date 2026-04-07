from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch import nn

from training.train_frontwide_dualmemory import (
    build_frontwide_dualmemory_parser,
    main,
    save_frontwide_dualmemory_checkpoint,
    run_frontwide_dualmemory_smoke_step,
)


class DummyDepthBranch(nn.Module):
    def forward(self, source_frames: torch.Tensor) -> torch.Tensor:
        return source_frames.mean(dim=2, keepdim=True) + 0.1


class DummyTargetModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, hidden_states: torch.Tensor, geometry_memory=None, appearance_memory=None, pose_embedding=None):
        return hidden_states + self.bias


def test_save_frontwide_dualmemory_checkpoint_round_trip(tmp_path: Path):
    model = DummyTargetModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    checkpoint_path = save_frontwide_dualmemory_checkpoint(model, optimizer, step=3, output_dir=tmp_path)

    assert checkpoint_path.exists()


def test_run_frontwide_dualmemory_smoke_step_writes_train_log(tmp_path: Path):
    batch = {
        "source_frames": torch.rand(1, 4, 3, 8, 10),
        "target_frames": torch.rand(1, 2, 3, 8, 10),
        "source_depth_gt": torch.rand(1, 4, 1, 8, 10) + 0.1,
        "target_depth_gt": torch.rand(1, 2, 1, 8, 10) + 0.1,
        "target_pose_embedding": torch.rand(1, 25),
    }
    target_model = DummyTargetModel()
    optimizer = torch.optim.AdamW(target_model.parameters(), lr=1e-3)

    log_path = run_frontwide_dualmemory_smoke_step(
        depth_branch=DummyDepthBranch(),
        target_model=target_model,
        optimizer=optimizer,
        batch=batch,
        output_dir=tmp_path,
    )

    record = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert set(record) >= {"step", "loss", "loss_diff", "loss_depth_src", "loss_geo_tgt"}


def test_frontwide_dualmemory_parser_accepts_dataset_backed_args():
    parser = build_frontwide_dualmemory_parser()

    args = parser.parse_args(
        [
            "--output-dir",
            "/tmp/out",
            "--data-root",
            "/scratch/project/prj-02-phai-lab/lulin/longtail/data_10chunk/by_uuid",
            "--max-items",
            "1",
            "--memory-length",
            "4",
            "--target-clip-length",
            "2",
            "--height",
            "96",
            "--width",
            "160",
            "--fixed-target",
            "front_left",
        ]
    )

    assert str(args.data_root).endswith("/data_10chunk/by_uuid")
    assert args.max_items == 1
    assert args.memory_length == 4
    assert args.target_clip_length == 2
    assert args.height == 96
    assert args.width == 160
    assert args.fixed_target == "front_left"


def test_frontwide_dualmemory_main_runs_one_dataset_backed_step(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "train_frontwide_dualmemory.py",
            "--output-dir",
            str(tmp_path),
            "--data-root",
            "/scratch/project/prj-02-phai-lab/lulin/longtail/data_10chunk/by_uuid",
            "--max-items",
            "1",
            "--memory-length",
            "4",
            "--target-clip-length",
            "2",
            "--height",
            "96",
            "--width",
            "160",
            "--fixed-target",
            "front_left",
            "--num-steps",
            "1",
        ],
    )

    main()

    log_path = tmp_path / "train_log.jsonl"
    assert log_path.exists()
    record = json.loads(log_path.read_text(encoding="utf-8").strip())
    assert set(record) >= {"step", "loss", "loss_diff", "loss_depth_src", "loss_geo_tgt"}
    assert record["loss_diff"] > 0.0
