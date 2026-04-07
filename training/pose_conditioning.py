from __future__ import annotations

import torch


def build_target_pose_embedding(extrinsics: torch.Tensor, intrinsics: torch.Tensor | None = None) -> torch.Tensor:
    batch_size = extrinsics.shape[0]
    flat_extrinsics = extrinsics.reshape(batch_size, -1)
    if intrinsics is None:
        return flat_extrinsics
    flat_intrinsics = intrinsics.reshape(batch_size, -1)
    return torch.cat([flat_extrinsics, flat_intrinsics], dim=1)
