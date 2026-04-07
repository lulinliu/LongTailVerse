from __future__ import annotations

import torch


def build_appearance_memory(source_frames: torch.Tensor) -> torch.Tensor:
    return source_frames.flatten(3).permute(0, 1, 3, 2)
