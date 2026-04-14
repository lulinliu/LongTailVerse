from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
import torch.distributed as dist
from torch import nn
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader, DistributedSampler

from training.collate_frontwide_dualmemory import frontwide_dualmemory_collate
from training.config_frontwide_dualmemory import FrontwideDualMemoryDataConfig
from training.depth_branch_dualmemory import JointTrainableDepthBranch, build_trainable_depthcrafter_predictor
from training.dataset_frontwide_dualmemory import FrontwideDualMemoryDataset
from training.distributed import DistributedState, get_distributed_state_from_env
from training.dualmemory_model import DualMemoryTargetModel
from training.forward_dualmemory import compute_dualmemory_losses


def _unwrap_module(model):
    return model.module if hasattr(model, "module") else model


def _append_train_record(log_path: Path, record: dict, *, is_main_process: bool) -> None:
    if not is_main_process:
        return
    with log_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record) + "\n")


def save_frontwide_dualmemory_checkpoint(model, optimizer, step: int, output_dir: Path) -> Path:
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"frontwide_dualmemory_step_{step:06d}.pt"
    torch.save(
        {
            "step": step,
            "model": _unwrap_module(model).state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        checkpoint_path,
    )
    return checkpoint_path


def run_frontwide_dualmemory_smoke_step(
    *,
    depth_branch=None,
    target_model=None,
    model=None,
    optimizer,
    batch: dict,
    output_dir: Path,
    step: int = 1,
    is_main_process: bool = True,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    optimizer.zero_grad(set_to_none=True)
    if model is not None:
        losses = model(batch)
    else:
        losses = compute_dualmemory_losses(depth_branch=depth_branch, target_model=target_model, batch=batch)
    losses["loss"].backward()
    optimizer.step()

    record = {"step": step, **{key: float(value.detach().cpu()) for key, value in losses.items()}}
    log_path = output_dir / "train_log.jsonl"
    _append_train_record(log_path, record, is_main_process=is_main_process)
    return log_path


class _BootstrapDepthPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(in_channels=3, out_channels=1, kernel_size=1)

    def forward(self, source_frames: torch.Tensor) -> torch.Tensor:
        batch_size, num_frames, channels, height, width = source_frames.shape
        flat_frames = source_frames.reshape(batch_size * num_frames, channels, height, width)
        depth = self.proj(flat_frames).reshape(batch_size, num_frames, 1, height, width)
        return depth.abs() + 0.1


class _BootstrapTargetBackbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.video_proj = nn.Conv2d(in_channels=3, out_channels=3, kernel_size=1)
        self.geometry_proj = nn.Linear(4, 3)
        self.appearance_proj = nn.Linear(3, 3)
        self.pose_proj = nn.Linear(25, 3)

    def forward(self, hidden_states: torch.Tensor, geometry_memory=None, appearance_memory=None, pose_embedding=None):
        batch_size, num_frames, channels, height, width = hidden_states.shape
        flat_hidden = hidden_states.reshape(batch_size * num_frames, channels, height, width)
        output = self.video_proj(flat_hidden).reshape(batch_size, num_frames, channels, height, width)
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


class FrontwideDualMemoryTrainModule(nn.Module):
    def __init__(self, *, depth_branch: nn.Module, target_model: nn.Module):
        super().__init__()
        self.depth_branch = depth_branch
        self.target_model = target_model

    def forward(self, batch: dict) -> dict[str, torch.Tensor]:
        return compute_dualmemory_losses(
            depth_branch=self.depth_branch,
            target_model=self.target_model,
            batch=batch,
        )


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
    parser.add_argument("--geometry-height", type=int, default=128)
    parser.add_argument("--geometry-width", type=int, default=192)
    parser.add_argument("--fixed-target", type=str, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--depth-unet-path",
        type=Path,
        default=Path("/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/checkpoints/DepthCrafter"),
    )
    parser.add_argument(
        "--depth-pretrain-path",
        type=Path,
        default=Path("/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/checkpoints/stable-video-diffusion-img2vid"),
    )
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
        geometry_output_size=(args.geometry_height, args.geometry_width),
        fixed_target=args.fixed_target,
        max_items=args.max_items,
        uuid_allowlist_json=args.uuid_allowlist_json,
    )


def _move_batch_to_device(batch: dict, device: torch.device) -> dict:
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def _build_dataset_dataloader(args: argparse.Namespace, dist_state: DistributedState) -> DataLoader:
    dataset = FrontwideDualMemoryDataset(config=_build_dataset_config(args))
    if len(dataset) == 0:
        raise ValueError("frontwide dual-memory dataset is empty after filtering")
    sampler = (
        DistributedSampler(
            dataset,
            num_replicas=dist_state.world_size,
            rank=dist_state.rank,
            shuffle=False,
        )
        if dist_state.enabled
        else None
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=frontwide_dualmemory_collate,
        sampler=sampler,
    )


def cleanup_frontwide_dualmemory_distributed(*, model, optimizer, device: torch.device, dist_state: DistributedState) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    if dist_state.enabled and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()

    del optimizer
    del model
    gc.collect()

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)


def main() -> None:
    parser = build_frontwide_dualmemory_parser()
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    dist_state = get_distributed_state_from_env()
    if dist_state.enabled:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(dist_state.local_rank)
        args.device = f"cuda:{dist_state.local_rank}"
    device = torch.device(args.device)

    if not dist_state.enabled or dist_state.is_main_process:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    depth_predictor = build_trainable_depthcrafter_predictor(
        unet_path=str(args.depth_unet_path),
        pre_train_path=str(args.depth_pretrain_path),
        torch_dtype=torch.float32,
    )
    train_model = FrontwideDualMemoryTrainModule(
        depth_branch=JointTrainableDepthBranch(depth_predictor=depth_predictor),
        target_model=DualMemoryTargetModel(backbone=_BootstrapTargetBackbone()),
    ).to(device)
    if dist_state.enabled:
        train_model = DDP(train_model, device_ids=[dist_state.local_rank], output_device=dist_state.local_rank)
    optimizer = AdamW(train_model.parameters(), lr=1e-3)
    log_path = None
    if args.synthetic_smoke:
        dataloader = [_build_synthetic_batch() for _ in range(args.num_steps)]
        sampler = None
    else:
        dataloader = _build_dataset_dataloader(args, dist_state)
        sampler = dataloader.sampler if isinstance(dataloader.sampler, DistributedSampler) else None
    step = 0
    epoch = 0
    while step < args.num_steps:
        if sampler is not None:
            sampler.set_epoch(epoch)
        for batch in dataloader:
            step += 1
            batch = _move_batch_to_device(batch, device)
            log_path = run_frontwide_dualmemory_smoke_step(
                model=train_model,
                optimizer=optimizer,
                batch=batch,
                output_dir=args.output_dir,
                step=step,
                is_main_process=(not dist_state.enabled or dist_state.is_main_process),
            )
            if step >= args.num_steps:
                break
        epoch += 1
    if not dist_state.enabled or dist_state.is_main_process:
        save_frontwide_dualmemory_checkpoint(train_model, optimizer, step=args.num_steps, output_dir=args.output_dir)
        print({"log_path": str(log_path), "output_dir": str(args.output_dir)})
    cleanup_frontwide_dualmemory_distributed(
        model=train_model,
        optimizer=optimizer,
        device=device,
        dist_state=dist_state,
    )


if __name__ == "__main__":
    main()
