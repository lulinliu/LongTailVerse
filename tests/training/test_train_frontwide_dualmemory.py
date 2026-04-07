from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DistributedSampler

from training.distributed import DistributedState
from training.train_frontwide_dualmemory import (
    _append_train_record,
    _build_dataset_dataloader,
    cleanup_frontwide_dualmemory_distributed,
    FrontwideDualMemoryTrainModule,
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


def test_frontwide_dualmemory_train_module_returns_loss_dict():
    batch = {
        "source_frames": torch.rand(1, 4, 3, 8, 10),
        "target_frames": torch.rand(1, 2, 3, 8, 10),
        "source_depth_gt": torch.rand(1, 4, 1, 8, 10) + 0.1,
        "target_depth_gt": torch.rand(1, 2, 1, 8, 10) + 0.1,
        "target_pose_embedding": torch.rand(1, 25),
    }
    model = FrontwideDualMemoryTrainModule(
        depth_branch=DummyDepthBranch(),
        target_model=DummyTargetModel(),
    )

    losses = model(batch)

    assert set(losses) >= {"loss", "loss_diff", "loss_depth_src", "loss_geo_tgt"}


def test_save_frontwide_dualmemory_checkpoint_round_trip(tmp_path: Path):
    model = DummyTargetModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    checkpoint_path = save_frontwide_dualmemory_checkpoint(model, optimizer, step=3, output_dir=tmp_path)

    assert checkpoint_path.exists()


def test_save_frontwide_dualmemory_checkpoint_uses_unwrapped_module_state_dict(tmp_path: Path):
    class WrappedModel:
        def __init__(self):
            self.module = DummyTargetModel()

        def state_dict(self):
            return {"module.bias": torch.tensor(1.0)}

    wrapped = WrappedModel()
    optimizer = torch.optim.AdamW(wrapped.module.parameters(), lr=1e-3)

    checkpoint_path = save_frontwide_dualmemory_checkpoint(wrapped, optimizer, step=3, output_dir=tmp_path)

    payload = torch.load(checkpoint_path, map_location="cpu")
    assert "module.bias" not in payload["model"]
    assert "bias" in payload["model"]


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


def test_run_frontwide_dualmemory_smoke_step_skips_log_when_not_main_process(tmp_path: Path):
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
        is_main_process=False,
    )

    assert not log_path.exists()


def test_append_train_record_is_main_process_gate(tmp_path: Path):
    log_path = tmp_path / "train_log.jsonl"

    _append_train_record(log_path, {"step": 1}, is_main_process=False)
    assert not log_path.exists()

    _append_train_record(log_path, {"step": 1}, is_main_process=True)
    assert log_path.exists()
    assert json.loads(log_path.read_text(encoding="utf-8").strip()) == {"step": 1}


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
            "--depth-unet-path",
            "/tmp/depth-unet",
            "--depth-pretrain-path",
            "/tmp/svd",
        ]
    )

    assert str(args.data_root).endswith("/data_10chunk/by_uuid")
    assert args.max_items == 1
    assert args.memory_length == 4
    assert args.target_clip_length == 2
    assert args.height == 96
    assert args.width == 160
    assert args.fixed_target == "front_left"
    assert str(args.depth_unet_path) == "/tmp/depth-unet"
    assert str(args.depth_pretrain_path) == "/tmp/svd"


def test_frontwide_dualmemory_main_runs_one_dataset_backed_step(tmp_path: Path, monkeypatch):
    calls = {}

    def fake_build_trainable_depthcrafter_predictor(**kwargs):
        calls.update(kwargs)
        return DummyDepthBranch()

    monkeypatch.setattr(
        "training.train_frontwide_dualmemory.build_trainable_depthcrafter_predictor",
        fake_build_trainable_depthcrafter_predictor,
    )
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
            "--depth-unet-path",
            "/tmp/depth-unet",
            "--depth-pretrain-path",
            "/tmp/svd",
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
    assert calls["unet_path"] == "/tmp/depth-unet"
    assert calls["pre_train_path"] == "/tmp/svd"


def test_build_dataset_dataloader_uses_distributed_sampler_when_enabled():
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

    dataloader = _build_dataset_dataloader(
        args,
        DistributedState(enabled=True, rank=0, world_size=2, local_rank=0),
    )

    assert isinstance(dataloader.sampler, DistributedSampler)


def test_cleanup_frontwide_dualmemory_distributed_destroys_process_group_in_order(monkeypatch):
    calls = []

    monkeypatch.setattr("training.train_frontwide_dualmemory.dist.is_initialized", lambda: True)
    monkeypatch.setattr("training.train_frontwide_dualmemory.dist.barrier", lambda: calls.append("barrier"))
    monkeypatch.setattr("training.train_frontwide_dualmemory.dist.destroy_process_group", lambda: calls.append("destroy"))
    monkeypatch.setattr("training.train_frontwide_dualmemory.gc.collect", lambda: calls.append("gc"))
    monkeypatch.setattr("training.train_frontwide_dualmemory.torch.cuda.empty_cache", lambda: calls.append("empty_cache"))
    monkeypatch.setattr(
        "training.train_frontwide_dualmemory.torch.cuda.synchronize",
        lambda device=None: calls.append(f"sync:{device}"),
    )

    model = DummyTargetModel()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    cleanup_frontwide_dualmemory_distributed(
        model=model,
        optimizer=optimizer,
        device=torch.device("cuda:0"),
        dist_state=DistributedState(enabled=True, rank=0, world_size=2, local_rank=0),
    )

    assert calls == ["sync:cuda:0", "barrier", "destroy", "gc", "empty_cache", "sync:cuda:0"]
