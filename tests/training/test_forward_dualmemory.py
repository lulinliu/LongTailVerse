from __future__ import annotations

import torch
from torch import nn

from training.forward_dualmemory import compute_dualmemory_losses


class DummyDepthBranch(nn.Module):
    def forward(self, source_frames: torch.Tensor) -> torch.Tensor:
        return source_frames.mean(dim=2, keepdim=True) + 0.1


class DummyTargetModel(nn.Module):
    def forward(self, hidden_states: torch.Tensor, geometry_memory=None, appearance_memory=None, pose_embedding=None):
        return hidden_states * 0.5


def test_compute_dualmemory_losses_returns_expected_keys():
    batch = {
        "source_frames": torch.rand(2, 4, 3, 16, 20),
        "source_frames_geometry": torch.rand(2, 4, 3, 32, 48),
        "target_frames": torch.rand(2, 2, 3, 16, 20),
        "source_depth_gt": torch.rand(2, 4, 1, 32, 48) + 0.1,
        "target_depth_gt": torch.rand(2, 2, 1, 32, 48) + 0.1,
        "target_memory_positions": torch.tensor([[1, 2], [1, 2]], dtype=torch.long),
        "target_pose_embedding": torch.rand(2, 25),
    }
    losses = compute_dualmemory_losses(
        depth_branch=DummyDepthBranch(),
        target_model=DummyTargetModel(),
        batch=batch,
    )

    assert set(losses) == {"loss", "loss_diff", "loss_depth_src", "loss_geo_tgt"}
    assert losses["loss"].ndim == 0
