from __future__ import annotations

import torch


def stage1_rig_collate(items: list[dict]) -> dict:
    tensor_keys = ["source_frames", "target_frames", "source_depth", "warp_render", "warp_mask"]
    batch = {key: torch.stack([item[key] for item in items], dim=0) for key in tensor_keys}
    batch["target_camera_id"] = torch.tensor([item["target_camera_id"] for item in items], dtype=torch.long)
    batch["uuid"] = [item["uuid"] for item in items]
    batch["target_camera"] = [item["target_camera"] for item in items]
    batch["prior_source"] = [item["prior_source"] for item in items]
    batch["source_indices"] = [item["source_indices"] for item in items]
    batch["target_indices"] = [item["target_indices"] for item in items]
    batch["lidar_indices"] = [item["lidar_indices"] for item in items]
    return batch
