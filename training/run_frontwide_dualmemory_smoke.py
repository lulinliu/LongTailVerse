from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from training.train_frontwide_dualmemory import run_frontwide_dualmemory_smoke_step


class _SmokeDepthBranch(nn.Module):
    def forward(self, source_frames: torch.Tensor) -> torch.Tensor:
        return source_frames.mean(dim=2, keepdim=True) + 0.1


class _SmokeTargetModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bias = nn.Parameter(torch.tensor(0.0))

    def forward(self, hidden_states: torch.Tensor, geometry_memory=None, appearance_memory=None, pose_embedding=None):
        return hidden_states + self.bias


def main():
    batch = {
        "source_frames": torch.rand(1, 4, 3, 8, 10),
        "target_frames": torch.rand(1, 2, 3, 8, 10),
        "source_depth_gt": torch.rand(1, 4, 1, 8, 10) + 0.1,
        "target_depth_gt": torch.rand(1, 2, 1, 8, 10) + 0.1,
        "target_pose_embedding": torch.rand(1, 25),
    }
    target_model = _SmokeTargetModel()
    optimizer = torch.optim.AdamW(target_model.parameters(), lr=1e-3)
    log_path = run_frontwide_dualmemory_smoke_step(
        depth_branch=_SmokeDepthBranch(),
        target_model=target_model,
        optimizer=optimizer,
        batch=batch,
        output_dir=Path("experiments_smoke/frontwide_dualmemory"),
    )
    print({"log_path": str(log_path)})


if __name__ == "__main__":
    main()
