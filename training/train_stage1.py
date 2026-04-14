from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.distributed as dist
from torch.optim import AdamW
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

from training.collate import stage1_rig_collate
from training.config import Stage1RigDataConfig
from training.dataset_rig_stage1 import Stage1RigDataset
from training.distributed import get_distributed_state_from_env
from training.forward_stage1 import compute_stage1_loss, load_stage1_components
from training.freeze import apply_stage1_freeze, get_trainable_parameters
from training.distributed import DistributedState
from training.validate_stage1 import save_stage1_preview


def build_train_stage1_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Minimal stage-1 training loop for rig-conditioned TrajectoryCrafter.")
    parser.add_argument("--data-root", type=Path, default=Path("/scratch/project/prj-02-phai-lab/lulin/longtail/data_10chunk/by_uuid"))
    parser.add_argument("--output-dir", type=Path, default=Path("/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs"))
    parser.add_argument("--model-name", type=str, default="/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/checkpoints/CogVideoX-Fun-V1.1-5b-InP")
    parser.add_argument("--transformer-path", type=str, default="/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/checkpoints/TrajectoryCrafter")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--clip-length", type=int, default=8)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument("--geometry-height", type=int, default=None)
    parser.add_argument("--geometry-width", type=int, default=None)
    parser.add_argument("--start-index", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--num-steps", type=int, default=10)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--save-every", type=int, default=5)
    parser.add_argument("--preview-every", type=int, default=5)
    parser.add_argument("--max-items", type=int, default=8)
    parser.add_argument("--uuid-allowlist-json", type=Path, default=Path("/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/qwen_frontwide_filter_simplecalib/merged/kept_uuids.json"))
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--prior-mode", type=str, choices=("lidar", "depthcrafter", "mixed"), default="lidar")
    parser.add_argument("--lidar-cache-root", type=Path, default=None)
    parser.add_argument("--depthcrafter-cache-root", type=Path, default=None)
    parser.add_argument("--depthcrafter-prior-prob", type=float, default=0.5)
    return parser


def validate_train_stage1_args(args) -> None:
    if not 0.0 <= args.depthcrafter_prior_prob <= 1.0:
        raise ValueError("depthcrafter_prior_prob must be in [0, 1]")
    if (args.geometry_height is None) != (args.geometry_width is None):
        raise ValueError("geometry_height and geometry_width must be set together")
    if args.start_index is not None and args.start_index < 0:
        raise ValueError("start_index must be non-negative when set")
    if args.prior_mode in {"lidar", "mixed"} and args.lidar_cache_root is None:
        raise ValueError("lidar_cache_root is required when prior_mode uses lidar")
    if args.prior_mode in {"depthcrafter", "mixed"} and args.depthcrafter_cache_root is None:
        raise ValueError("depthcrafter_cache_root is required when prior_mode uses depthcrafter")


def save_stage1_checkpoint(transformer, optimizer, step: int, output_dir: Path) -> Path:
    checkpoint_dir = output_dir / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoint_dir / f"stage1_step_{step:06d}.pt"
    state_dict_model = transformer.module if hasattr(transformer, "module") else transformer
    torch.save(
        {
            "step": step,
            "transformer": state_dict_model.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        checkpoint_path,
    )
    return checkpoint_path


def _move_optimizer_state_to_device(optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def load_stage1_checkpoint(transformer, optimizer, checkpoint_path: Path, map_location: str | torch.device) -> int:
    checkpoint = torch.load(checkpoint_path, map_location=map_location)
    state_dict_model = transformer.module if hasattr(transformer, "module") else transformer
    state_dict_model.load_state_dict(checkpoint["transformer"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    _move_optimizer_state_to_device(optimizer, torch.device(map_location))
    return int(checkpoint["step"])


def _build_dataset_config(args: argparse.Namespace) -> Stage1RigDataConfig:
    return Stage1RigDataConfig(
        data_root=args.data_root,
        clip_length=args.clip_length,
        output_size=(args.height, args.width),
        geometry_size=(
            (args.geometry_height, args.geometry_width)
            if args.geometry_height is not None and args.geometry_width is not None
            else None
        ),
        max_items=args.max_items,
        start_index=args.start_index,
        uuid_allowlist_json=args.uuid_allowlist_json,
        prior_mode=args.prior_mode,
        lidar_cache_root=args.lidar_cache_root,
        depthcrafter_cache_root=args.depthcrafter_cache_root,
        depthcrafter_prior_prob=args.depthcrafter_prior_prob,
    )


def _build_dataset_dataloader(args: argparse.Namespace, dist_state: DistributedState) -> DataLoader:
    dataset = Stage1RigDataset(config=_build_dataset_config(args))
    sampler = (
        DistributedSampler(
            dataset,
            num_replicas=dist_state.world_size,
            rank=dist_state.rank,
            shuffle=True,
        )
        if dist_state.enabled
        else None
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=(sampler is None),
        num_workers=args.num_workers,
        collate_fn=stage1_rig_collate,
        sampler=sampler,
    )


def main():
    parser = build_train_stage1_parser()
    args = parser.parse_args()
    validate_train_stage1_args(args)

    dist_state = get_distributed_state_from_env()
    if dist_state.enabled:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(dist_state.local_rank)
        args.device = f"cuda:{dist_state.local_rank}"

    run_dir = args.output_dir
    if not dist_state.enabled or dist_state.is_main_process:
        run_dir.mkdir(parents=True, exist_ok=True)

    dataloader = _build_dataset_dataloader(args, dist_state)
    sampler = dataloader.sampler if isinstance(dataloader.sampler, DistributedSampler) else None

    components = load_stage1_components(
        model_name=args.model_name,
        transformer_path=args.transformer_path,
        device=args.device,
    )
    trainable_names = apply_stage1_freeze(components.transformer)
    if dist_state.enabled:
        components.train_transformer = DDP(
            components.transformer,
            device_ids=[dist_state.local_rank],
            output_device=dist_state.local_rank,
            find_unused_parameters=False,
        )
    train_transformer = components.train_transformer or components.transformer
    optimizer = AdamW(get_trainable_parameters(train_transformer), lr=args.learning_rate)
    step = 0
    if args.resume_from is not None:
        step = load_stage1_checkpoint(
            components.transformer,
            optimizer,
            args.resume_from,
            map_location=args.device,
        )

    train_transformer.train()
    components.text_encoder.eval()
    components.vae.eval()

    log_path = run_dir / "train_log.jsonl"
    while step < args.num_steps:
        if sampler is not None:
            sampler.set_epoch(step)
        for batch in dataloader:
            torch.cuda.reset_peak_memory_stats(torch.device(args.device))
            optimizer.zero_grad(set_to_none=True)
            loss, logs = compute_stage1_loss(components, batch)
            loss.backward()
            optimizer.step()

            step += 1
            logs["max_memory_allocated_gb"] = (
                torch.cuda.max_memory_allocated(torch.device(args.device)) / (1024**3)
                if str(args.device).startswith("cuda")
                else 0.0
            )
            record = {"step": step, "rank": dist_state.rank, **logs}
            if not dist_state.enabled or dist_state.is_main_process:
                with log_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")

            if (not dist_state.enabled or dist_state.is_main_process) and step % args.preview_every == 0:
                save_stage1_preview(batch, run_dir / "previews", step)

            if (not dist_state.enabled or dist_state.is_main_process) and step % args.save_every == 0:
                save_stage1_checkpoint(components.train_transformer or components.transformer, optimizer, step, run_dir)

            if step >= args.num_steps:
                break

    summary = {"steps": step, "trainable_count": len(trainable_names), "log_path": str(log_path)}
    if not dist_state.enabled or dist_state.is_main_process:
        print(summary)
    if dist_state.enabled:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
