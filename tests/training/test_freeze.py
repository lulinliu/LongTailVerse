import torch.nn as nn

from training.freeze import apply_stage1_freeze


class TinyStage1Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.ref_patch_embed = nn.Linear(4, 4)
        self.perceiver_cross_attention = nn.ModuleList([nn.Linear(4, 4)])
        self.transformer_blocks = nn.ModuleList([nn.Linear(4, 4)])


def test_apply_stage1_freeze_only_keeps_conditioning_trainable():
    model = TinyStage1Model()

    trainable_names = apply_stage1_freeze(model)

    assert "ref_patch_embed.weight" in trainable_names
    assert "perceiver_cross_attention.0.weight" in trainable_names
    assert not model.transformer_blocks[0].weight.requires_grad
    assert model.ref_patch_embed.weight.requires_grad
    assert model.perceiver_cross_attention[0].weight.requires_grad
