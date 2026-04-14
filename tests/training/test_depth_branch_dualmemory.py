from __future__ import annotations

import torch
from torch import nn

from training.depth_branch_dualmemory import (
    JointTrainableDepthBranch,
    TrainableDepthCrafterPredictor,
    build_trainable_depthcrafter_predictor,
    compute_source_depth_loss,
)


class DummyDepthPredictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))

    def forward(self, source_frames: torch.Tensor) -> torch.Tensor:
        return source_frames.mean(dim=2, keepdim=True) * self.scale + 0.1


class FakeLatentDistribution:
    def __init__(self, tensor: torch.Tensor):
        self._tensor = tensor

    def mode(self) -> torch.Tensor:
        return self._tensor


class FakeVAEEncodeResult:
    def __init__(self, tensor: torch.Tensor):
        self.latent_dist = FakeLatentDistribution(tensor)


class FakeVAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(1.0))
        self.dtype = torch.float32

    def encode(self, video: torch.Tensor) -> FakeVAEEncodeResult:
        latent = video.mean(dim=1, keepdim=True)[:, :, ::8, ::8] * self.scale
        latent = latent.repeat(1, 4, 1, 1)
        return FakeVAEEncodeResult(latent)


class FakeImageEncoderOutput:
    def __init__(self, image_embeds: torch.Tensor):
        self.image_embeds = image_embeds


class FakeImageEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(3, 1024)

    def forward(self, pixels: torch.Tensor) -> FakeImageEncoderOutput:
        pooled = pixels.mean(dim=(2, 3))
        return FakeImageEncoderOutput(self.proj(pooled))


class FakeFeatureExtractor:
    def __call__(self, images: torch.Tensor, **kwargs):
        return type("PixelValues", (), {"pixel_values": images})()


class FakeScheduler:
    def __init__(self):
        self.timesteps = []

    def set_timesteps(self, num_inference_steps: int, device=None):
        self.timesteps = [torch.tensor(float(index), device=device) for index in range(num_inference_steps)]

    def scale_model_input(self, latents: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
        return latents

    def step(self, noise_pred: torch.Tensor, timestep: torch.Tensor, latents: torch.Tensor):
        return type("SchedulerStepOutput", (), {"prev_sample": latents - noise_pred * 0.1})()


class FakeDepthCrafterUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Conv2d(8, 4, kernel_size=1)
        self.config = type("Config", (), {"in_channels": 8, "out_channels": 4})()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def forward(self, sample, timestep, encoder_hidden_states, added_time_ids, return_dict=True):
        batch, frames, channels, height, width = sample.shape
        flat = sample.reshape(batch * frames, channels, height, width)
        out = self.proj(flat).reshape(batch, frames, 4, height, width)
        return (out,)


class FakeDepthCrafterPipeline:
    def __init__(self, unet: nn.Module):
        self.unet = unet
        self.vae = FakeVAE()
        self.image_encoder = FakeImageEncoder()
        self.feature_extractor = FakeFeatureExtractor()
        self.scheduler = FakeScheduler()

    @classmethod
    def from_pretrained(cls, pre_train_path, unet=None, torch_dtype=None, variant=None):
        return cls(unet=unet)

    def check_inputs(self, image, height, width):
        if height % 8 != 0 or width % 8 != 0:
            raise ValueError("invalid spatial size")

    def _get_add_time_ids(self, *args, dtype=None, batch_size=1, **kwargs):
        return torch.zeros(batch_size, 3, dtype=dtype or torch.float32)

    def prepare_latents(
        self,
        batch_size,
        num_frames,
        num_channels_latents,
        height,
        width,
        dtype,
        device,
        generator,
        latents=None,
    ):
        return torch.zeros(
            batch_size,
            num_frames,
            num_channels_latents // 2,
            height // 8,
            width // 8,
            dtype=dtype,
            device=device,
        )

    def decode_latents(self, latents: torch.Tensor, num_frames: int, decode_chunk_size: int = 14):
        batch, frames, channels, height, width = latents.shape
        video = latents.mean(dim=2, keepdim=True).repeat(1, 1, 3, 8, 8)
        video = video.reshape(batch * frames, 3, height * 8, width * 8)
        return video.reshape(batch, frames, 3, height * 8, width * 8).permute(0, 2, 1, 3, 4)


def test_joint_trainable_depth_branch_returns_expected_shape():
    branch = JointTrainableDepthBranch(depth_predictor=DummyDepthPredictor())
    source_frames = torch.rand(2, 4, 3, 16, 20)

    depth = branch(source_frames)

    assert depth.shape == (2, 4, 1, 16, 20)
    assert depth.dtype == source_frames.dtype


def test_joint_trainable_depth_branch_exposes_trainable_parameters():
    branch = JointTrainableDepthBranch(depth_predictor=DummyDepthPredictor())

    params = [param for param in branch.parameters() if param.requires_grad]

    assert len(params) == 1


def test_build_trainable_depthcrafter_predictor_loads_depthcrafter_compatible_weights(monkeypatch):
    calls = {}

    class RecordingUNet(FakeDepthCrafterUNet):
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls["unet_path"] = path
            calls["unet_kwargs"] = kwargs
            return cls()

    class RecordingPipeline(FakeDepthCrafterPipeline):
        @classmethod
        def from_pretrained(cls, path, **kwargs):
            calls["pretrain_path"] = path
            calls["pipe_kwargs"] = kwargs
            return cls(unet=kwargs["unet"])

    monkeypatch.setattr(
        "training.depth_branch_dualmemory.DiffusersUNetSpatioTemporalConditionModelDepthCrafter",
        RecordingUNet,
    )
    monkeypatch.setattr(
        "training.depth_branch_dualmemory.DepthCrafterPipeline",
        RecordingPipeline,
    )

    predictor = build_trainable_depthcrafter_predictor(
        unet_path="/tmp/depth-unet",
        pre_train_path="/tmp/svd",
        torch_dtype=torch.float32,
    )

    assert isinstance(predictor, TrainableDepthCrafterPredictor)
    assert calls["unet_path"] == "/tmp/depth-unet"
    assert calls["pretrain_path"] == "/tmp/svd"
    assert calls["pipe_kwargs"]["unet"] is predictor.unet


def test_trainable_depthcrafter_predictor_returns_expected_shape():
    predictor = TrainableDepthCrafterPredictor(pipe=FakeDepthCrafterPipeline(unet=FakeDepthCrafterUNet()))
    source_frames = torch.rand(2, 4, 3, 16, 24)

    depth = predictor(source_frames)

    assert depth.shape == (2, 4, 1, 16, 24)
    assert depth.dtype == source_frames.dtype
    assert torch.all(depth > 0)


def test_compute_source_depth_loss_matches_prediction_and_target_shapes():
    branch = JointTrainableDepthBranch(depth_predictor=DummyDepthPredictor())
    source_frames = torch.rand(2, 4, 3, 8, 10)
    pred = branch(source_frames)
    target = torch.ones_like(pred)

    loss = compute_source_depth_loss(pred_depth=pred, source_depth_gt=target)

    assert loss.ndim == 0
    assert loss.item() >= 0.0
