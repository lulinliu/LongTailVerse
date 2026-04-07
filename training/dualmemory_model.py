from __future__ import annotations

from torch import nn
import torch


class DualMemoryTargetModel(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.backbone = backbone

    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        geometry_memory: torch.Tensor | None = None,
        appearance_memory: torch.Tensor | None = None,
        pose_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return self.backbone(
            hidden_states=hidden_states,
            geometry_memory=geometry_memory,
            appearance_memory=appearance_memory,
            pose_embedding=pose_embedding,
        )
