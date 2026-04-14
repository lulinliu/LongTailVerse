from __future__ import annotations

import torch


def frontwide_dualmemory_collate(items: list[dict]) -> dict:
    batch = {
        "source_frames": torch.stack([item["source_frames"] for item in items], dim=0),
        "source_frames_geometry": torch.stack([item["source_frames_geometry"] for item in items], dim=0),
        "target_frames": torch.stack([item["target_frames"] for item in items], dim=0),
        "source_depth_gt": torch.stack([item["source_depth_gt"] for item in items], dim=0),
        "target_depth_gt": torch.stack([item["target_depth_gt"] for item in items], dim=0),
        "target_pose_embedding": torch.stack([item["target_pose_embedding"] for item in items], dim=0),
        "target_memory_positions": torch.tensor([item["target_memory_positions"] for item in items], dtype=torch.long),
        "target_camera_id": torch.tensor([item["target_camera_id"] for item in items], dtype=torch.long),
        "uuid": [item["uuid"] for item in items],
        "target_camera": [item["target_camera"] for item in items],
        "source_indices": [item["source_indices"] for item in items],
        "target_source_indices": [item["target_source_indices"] for item in items],
        "target_indices": [item["target_indices"] for item in items],
    }
    return batch
