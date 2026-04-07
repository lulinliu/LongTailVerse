from __future__ import annotations

import torch

from training.appearance_memory import build_appearance_memory
from training.depth_branch_dualmemory import compute_source_depth_loss
from training.geometry_memory import build_geometry_memory


def compute_dualmemory_losses(*, depth_branch, target_model, batch: dict) -> dict[str, torch.Tensor]:
    source_frames = batch["source_frames"]
    target_frames = batch["target_frames"]
    source_depth_gt = batch["source_depth_gt"]
    target_depth_gt = batch["target_depth_gt"]
    pose_embedding = batch["target_pose_embedding"]

    pred_depth = depth_branch(source_frames)
    geometry_outputs = build_geometry_memory(source_frames=source_frames, source_depth=pred_depth)
    appearance_memory = build_appearance_memory(source_frames)

    target_prediction = target_model(
        hidden_states=target_frames,
        geometry_memory=geometry_outputs["geometry_tokens"],
        appearance_memory=appearance_memory,
        pose_embedding=pose_embedding,
    )

    target_mask = geometry_outputs["target_mask"][:, : target_frames.shape[1]]
    loss_diff = torch.nn.functional.mse_loss(target_prediction.float(), target_frames.float())
    loss_depth_src = compute_source_depth_loss(pred_depth=pred_depth, source_depth_gt=source_depth_gt)
    loss_geo_tgt = torch.nn.functional.l1_loss(target_mask.float(), (target_depth_gt > 0).float())
    loss = loss_diff + loss_depth_src + loss_geo_tgt
    return {
        "loss": loss,
        "loss_diff": loss_diff,
        "loss_depth_src": loss_depth_src,
        "loss_geo_tgt": loss_geo_tgt,
    }
