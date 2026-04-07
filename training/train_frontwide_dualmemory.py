from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch import nn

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


def run_frontwide_dualmemory_smoke_step(*, depth_branch, target_model, optimizer, batch: dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    optimizer.zero_grad(set_to_none=True)
    losses = compute_dualmemory_losses(depth_branch=depth_branch, target_model=target_model, batch=batch)
    losses["loss"].backward()
    optimizer.step()

    record = {"step": 1, **{key: float(value.detach().cpu()) for key, value in losses.items()}}
    log_path = output_dir / "train_log.jsonl"
    log_path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return log_path


class _SyntheticDepthBranch(nn.Module):
    def forward(self, source_frames: torch.Tensor) -> torch.Tensor:
        return source_frames.mean(dim=2, keepdim=True) + 0.1


class _SyntheticTargetModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, hidden_states: torch.Tensor, geometry_memory=None, appearance_memory=None, pose_embedding=None):
        return hidden_states + self.bias


def build_frontwide_dualmemory_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Minimal frontwide dual-memory trainer.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--num-steps", type=int, default=1)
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


def main() -> None:
    parser = build_frontwide_dualmemory_parser()
    args = parser.parse_args()
    torch.manual_seed(args.seed)

    if not args.synthetic_smoke:
        raise NotImplementedError("Non-synthetic frontwide dual-memory training is not implemented yet.")

    target_model = _SyntheticTargetModel()
    optimizer = torch.optim.AdamW(target_model.parameters(), lr=1e-3)
    depth_branch = _SyntheticDepthBranch()
    log_path = None
    for _ in range(args.num_steps):
        log_path = run_frontwide_dualmemory_smoke_step(
            depth_branch=depth_branch,
            target_model=target_model,
            optimizer=optimizer,
            batch=_build_synthetic_batch(),
            output_dir=args.output_dir,
        )
    save_frontwide_dualmemory_checkpoint(target_model, optimizer, step=args.num_steps, output_dir=args.output_dir)
    print({"log_path": str(log_path), "output_dir": str(args.output_dir)})


if __name__ == "__main__":
    main()
