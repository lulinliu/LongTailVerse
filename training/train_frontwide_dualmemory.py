from __future__ import annotations

import json
from pathlib import Path

import torch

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
