from __future__ import annotations

import torch
from torch import nn

from training.depth_branch_dualmemory import (
    JointTrainableDepthBranch,
    compute_source_depth_loss,
)


class DummyDepthPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, source_frames: torch.Tensor) -> torch.Tensor:
        return source_frames.mean(dim=2, keepdim=True) * self.scale + 0.1


def test_joint_trainable_depth_branch_returns_expected_shape():
    branch = JointTrainableDepthBranch(depth_predictor=DummyDepthPredictor())
    source_frames = torch.rand(2, 4, 3, 16, 20)

    depth = branch(source_frames)

    assert depth.shape == (2, 4, 1, 16, 20)
    assert depth.dtype == source_frames.dtype


def test_joint_trainable_depth_branch_exposes_trainable_parameters():
    branch = JointTrainableDepthBranch(depth_predictor=DummyDepthPredictor())

    params = [param for param in branch.parameters() if param.requires_grad]

    assert len(params) == 1


def test_compute_source_depth_loss_matches_prediction_and_target_shapes():
    branch = JointTrainableDepthBranch(depth_predictor=DummyDepthPredictor())
    source_frames = torch.rand(2, 4, 3, 8, 10)
    pred = branch(source_frames)
    target = torch.ones_like(pred)

    loss = compute_source_depth_loss(pred_depth=pred, source_depth_gt=target)

    assert loss.ndim == 0
    assert loss.item() >= 0.0
