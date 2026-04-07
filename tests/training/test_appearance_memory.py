import torch

from training.appearance_memory import build_appearance_memory


def test_build_appearance_memory_packs_video_tokens():
    source_frames = torch.rand(2, 4, 3, 16, 20)

    tokens = build_appearance_memory(source_frames)

    assert tokens.shape == (2, 4, 16 * 20, 3)
