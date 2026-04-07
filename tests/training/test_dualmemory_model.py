from __future__ import annotations

import torch
from torch import nn

from training.dualmemory_model import DualMemoryTargetModel


class DummyBackbone(nn.Module):
    def forward(
        self,
        hidden_states: torch.Tensor,
        geometry_memory: torch.Tensor | None = None,
        appearance_memory: torch.Tensor | None = None,
        pose_embedding: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output = hidden_states
        if geometry_memory is not None:
            output = output + geometry_memory.mean(dim=(1, 2, 3)).view(-1, 1, 1, 1, 1)
        if appearance_memory is not None:
            output = output + appearance_memory.mean(dim=(1, 2, 3)).view(-1, 1, 1, 1, 1)
        if pose_embedding is not None:
            output = output + pose_embedding.mean(dim=1).view(-1, 1, 1, 1, 1)
        return output


def test_dualmemory_model_accepts_optional_memories_and_pose():
    model = DualMemoryTargetModel(backbone=DummyBackbone())
    hidden = torch.zeros(2, 4, 3, 8, 10)
    geometry = torch.ones(2, 4, 80, 4)
    appearance = torch.ones(2, 4, 80, 3)
    pose = torch.ones(2, 25)

    output = model(
        hidden_states=hidden,
        geometry_memory=geometry,
        appearance_memory=appearance,
        pose_embedding=pose,
    )

    assert output.shape == hidden.shape


def test_dualmemory_model_preserves_plain_backbone_path():
    model = DualMemoryTargetModel(backbone=DummyBackbone())
    hidden = torch.zeros(1, 2, 3, 4, 5)

    output = model(hidden_states=hidden)

    assert torch.equal(output, hidden)
