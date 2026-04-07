from __future__ import annotations

import torch


def build_geometry_memory(*, source_frames: torch.Tensor, source_depth: torch.Tensor) -> dict[str, torch.Tensor]:
    geometry_tokens = torch.cat([source_frames, source_depth], dim=2).flatten(3).permute(0, 1, 3, 2)
    target_mask = (source_depth > 0).to(source_frames.dtype)
    return {
        "geometry_tokens": geometry_tokens,
        "target_render": source_frames,
        "target_mask": target_mask,
    }
