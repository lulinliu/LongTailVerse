from __future__ import annotations

import torch
from torch import nn


class JointTrainableDepthBranch(nn.Module):
    def __init__(self, depth_predictor: nn.Module):
        super().__init__()
        self.depth_predictor = depth_predictor

    def forward(self, source_frames: torch.Tensor) -> torch.Tensor:
        pred_depth = self.depth_predictor(source_frames)
        if pred_depth.ndim != 5:
            raise ValueError(f"predicted depth must be 5D [B, T, 1, H, W], got shape {tuple(pred_depth.shape)}")
        return pred_depth.to(dtype=source_frames.dtype)


def compute_source_depth_loss(*, pred_depth: torch.Tensor, source_depth_gt: torch.Tensor) -> torch.Tensor:
    if pred_depth.shape != source_depth_gt.shape:
        raise ValueError(
            f"predicted depth and source_depth_gt must match exactly, got {tuple(pred_depth.shape)} vs {tuple(source_depth_gt.shape)}"
        )
    return torch.nn.functional.l1_loss(pred_depth.float(), source_depth_gt.float())
