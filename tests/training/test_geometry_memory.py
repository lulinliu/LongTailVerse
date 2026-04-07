import torch

from training.geometry_memory import build_geometry_memory


def test_build_geometry_memory_returns_tokens_render_and_mask():
    source_frames = torch.rand(2, 4, 3, 32, 48)
    source_depth = torch.rand(2, 4, 1, 32, 48) + 0.1

    outputs = build_geometry_memory(source_frames=source_frames, source_depth=source_depth)

    assert outputs["geometry_tokens"].shape == (2, 4, 32 * 48, 4)
    assert outputs["target_render"].shape == (2, 4, 3, 32, 48)
    assert outputs["target_mask"].shape == (2, 4, 1, 32, 48)
