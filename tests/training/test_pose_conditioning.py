import torch

from training.pose_conditioning import build_target_pose_embedding


def test_build_target_pose_embedding_returns_stable_shape():
    extrinsics = torch.eye(4).unsqueeze(0).repeat(2, 1, 1)
    intrinsics = torch.tensor(
        [
            [[500.0, 0.0, 320.0], [0.0, 500.0, 180.0], [0.0, 0.0, 1.0]],
            [[510.0, 0.0, 320.0], [0.0, 510.0, 180.0], [0.0, 0.0, 1.0]],
        ]
    )

    embedding = build_target_pose_embedding(extrinsics=extrinsics, intrinsics=intrinsics)

    assert embedding.shape == (2, 25)
    assert torch.allclose(embedding[0], build_target_pose_embedding(extrinsics[:1], intrinsics[:1])[0])
