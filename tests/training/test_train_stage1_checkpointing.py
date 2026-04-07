import torch
import torch.nn as nn
from torch.optim import AdamW

from training.train_stage1 import load_stage1_checkpoint, save_stage1_checkpoint


def test_stage1_checkpoint_round_trip_restores_model_optimizer_and_step(tmp_path):
    model = nn.Linear(4, 2)
    optimizer = AdamW(model.parameters(), lr=1e-3)

    inputs = torch.randn(3, 4)
    target = torch.randn(3, 2)
    loss = torch.nn.functional.mse_loss(model(inputs), target)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    saved_weight = model.weight.detach().clone()
    checkpoint_path = save_stage1_checkpoint(model, optimizer, step=7, output_dir=tmp_path)

    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    new_optimizer = AdamW(model.parameters(), lr=1e-3)

    resumed_step = load_stage1_checkpoint(model, new_optimizer, checkpoint_path, map_location="cpu")

    assert resumed_step == 7
    assert torch.allclose(model.weight, saved_weight)
    assert new_optimizer.state_dict()["state"]
