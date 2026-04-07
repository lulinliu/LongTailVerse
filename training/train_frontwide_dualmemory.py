from __future__ import annotations

import argparse
import json
from itertools import cycle
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from training.collate_frontwide_dualmemory import frontwide_dualmemory_collate
from training.config_frontwide_dualmemory import FrontwideDualMemoryDataConfig
from training.depth_branch_dualmemory import JointTrainableDepthBranch
from training.dataset_frontwide_dualmemory import FrontwideDualMemoryDataset
from training.dualmemory_model import DualMemoryTargetModel
from training.forward_dualmemory import compute_dualmemory_losses


def save_frontwide_dualmemory_checkpoint(model, optimizer, step: int, output_dir: Path) -> Path:
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"frontwide_dualmemory_step_{step:06d}.pt"
    torch.save(
        {
            "step": step,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        checkpoint_path,
    )
    return checkpoint_path


def run_frontwide_dualmemory_smoke_step(
    *,
    depth_branch,
    target_model,
    optimizer,
    batch: dict,
    output_dir: Path,
    step: int = 1,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    optimizer.zero_grad(set_to_none=True)
    losses = compute_dualmemory_losses(depth_branch=depth_branch, target_model=target_model, batch=batch)
    losses["loss"].backward()
    optimizer.step()

    record = {"step": step, **{key: float(value.detach().cpu()) for key, value in losses.items()}}
    log_path = output_dir / "train_log.jsonl"
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")
    return log_path


class _BootstrapDepthPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv3d(in_channels=3, out_channels=1, kernel_size=1)

    def forward(self, source_frames: torch.Tensor) -> torch.Tensor:
        video = source_frames.permute(0, 2, 1, 3, 4)
        depth = self.proj(video).permute(0, 2, 1, 3, 4)
        return depth.abs() + 0.1


class _BootstrapTargetBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.video_proj = nn.Conv3d(in_channels=3, out_channels=3, kernel_size=1)
        self.geometry_proj = nn.Linear(4, 3)
        self.appearance_proj = nn.Linear(3, 3)
        self.pose_proj = nn.Linear(25, 3)

    def forward(self, hidden_states: torch.Tensor, geometry_memory=None, appearance_memory=None, pose_embedding=None):
        video = hidden_states.permute(0, 2, 1, 3, 4)
        output = self.video_proj(video).permute(0, 2, 1, 3, 4)
        batch_size = hidden_states.shape[0]
        if geometry_memory is not None:
            geometry_summary = geometry_memory.mean(dim=(1, 2))
            geometry_bias = self.geometry_proj(geometry_summary).view(batch_size, 1, 3, 1, 1)
            output = output + geometry_bias
        if appearance_memory is not None:
            appearance_summary = appearance_memory.mean(dim=(1, 2))
            appearance_bias = self.appearance_proj(appearance_summary).view(batch_size, 1, 3, 1, 1)
            output = output + appearance_bias
        if pose_embedding is not None:
            pose_bias = self.pose_proj(pose_embedding).view(batch_size, 1, 3, 1, 1)
            output = output + pose_bias
        return output


def build_frontwide_dualmemory_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Minimal frontwide dual-memory trainer.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-steps", type=int, default=1)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--uuid-allowlist-json", type=Path, default=None)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--memory-length", type=int, default=64)
    parser.add_argument("--memory-stride", type=int, default=2)
    parser.add_argument("--target-clip-length", type=int, default=16)
    parser.add_argument("--target-stride", type=int, default=2)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument("--fixed-target", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--synthetic-smoke", action="store_true", default=False)
    parser.add_argument("--seed", type=int, default=0)
    return parser


def _build_synthetic_batch() -> dict:
    return {
        "source_frames": torch.rand(1, 4, 3, 8, 10),
        "target_frames": torch.rand(1, 2, 3, 8, 10),
        "source_depth_gt": torch.rand(1, 4, 1, 8, 10) + 0.1,
        "target_depth_gt": torch.rand(1, 2, 1, 8, 10) + 0.1,
        "target_pose_embedding": torch.rand(1, 25),
    }


def _build_dataset_config(args: argparse.Namespace) -> FrontwideDualMemoryDataConfig:
    if args.data_root is None:
        raise ValueError("--data-root is required for non-synthetic frontwide dual-memory training")
    return FrontwideDualMemoryDataConfig(
        data_root=args.data_root,
        memory_length=args.memory_length,
        memory_stride=args.memory_stride,
        target_clip_length=args.target_clip_length,
        target_stride=args.target_stride,
        output_size=(args.height, args.width),
        fixed_target=args.fixed_target,
        max_items=args.max_items,
        uuid_allowlist_json=args.uuid_allowlist_json,
    )


def _build_dataset_dataloader(args: argparse.Namespace) -> DataLoader:
    dataset = FrontwideDualMemoryDataset(config=_build_dataset_config(args))
    if len(dataset) == 0:
        raise ValueError("frontwide dual-memory dataset is empty after filtering")
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=frontwide_dualmemory_collate,
    )


def main() -> None:
    parser = build_frontwide_dualmemory_parser()
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    depth_branch = JointTrainableDepthBranch(depth_predictor=_BootstrapDepthPredictor())
    target_model = DualMemoryTargetModel(backbone=_BootstrapTargetBackbone())
    optimizer = torch.optim.AdamW(
        list(target_model.parameters()) + list(depth_branch.parameters()),
        lr=1e-3,
    )
    log_path = None
    if args.synthetic_smoke:
        step_iterable = (_build_synthetic_batch() for _ in range(args.num_steps))
    else:
        step_iterable = cycle(_build_dataset_dataloader(args))

    for step in range(1, args.num_steps + 1):
        batch = next(step_iterable)
        log_path = run_frontwide_dualmemory_smoke_step(
            depth_branch=depth_branch,
            target_model=target_model,
            optimizer=optimizer,
            batch=batch,
            output_dir=args.output_dir,
            step=step,
        )
    save_frontwide_dualmemory_checkpoint(target_model, optimizer, step=args.num_steps, output_dir=args.output_dir)
    print({"log_path": str(log_path), "output_dir": str(args.output_dir)})


if __name__ == "__main__":
    main()
