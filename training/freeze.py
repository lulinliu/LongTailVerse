from __future__ import annotations

from torch import nn


TRAINABLE_STAGE1_PREFIXES = ("ref_patch_embed", "perceiver_cross_attention")


def apply_stage1_freeze(model: nn.Module) -> list[str]:
    for parameter in model.parameters():
        parameter.requires_grad = False

    trainable_names: list[str] = []
    for name, parameter in model.named_parameters():
        if name.startswith(TRAINABLE_STAGE1_PREFIXES):
            parameter.requires_grad = True
            trainable_names.append(name)
    return trainable_names


def get_trainable_parameters(model: nn.Module):
    return [parameter for parameter in model.parameters() if parameter.requires_grad]
