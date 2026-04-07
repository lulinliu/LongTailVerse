from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from DepthCrafter.depthcrafter.depth_crafter_ppl import DepthCrafterPipeline
from DepthCrafter.depthcrafter.unet import DiffusersUNetSpatioTemporalConditionModelDepthCrafter


class TrainableDepthCrafterPredictor(nn.Module):
    def __init__(self, pipe: nn.Module, *, noise_aug_strength: float = 0.02):
        super().__init__()
        self.pipe = pipe
        self.unet = pipe.unet
        self.vae = pipe.vae
        self.image_encoder = pipe.image_encoder
        self.feature_extractor = pipe.feature_extractor
        self.scheduler = pipe.scheduler
        self.noise_aug_strength = noise_aug_strength

        latent_channels = getattr(getattr(self.unet, "config", None), "out_channels", 4)
        self.depth_head = nn.Conv2d(latent_channels, 1, kernel_size=1)

    def _encode_video_embeddings(self, source_frames: torch.Tensor) -> torch.Tensor:
        batch_size, num_frames, channels, height, width = source_frames.shape
        flat_frames = source_frames.reshape(batch_size * num_frames, channels, height, width).float()
        resized_frames = F.interpolate(flat_frames, size=(224, 224), mode="bilinear", align_corners=False)
        pixel_values = self.feature_extractor(
            images=resized_frames,
            do_normalize=True,
            do_center_crop=False,
            do_resize=False,
            do_rescale=False,
            return_tensors="pt",
        ).pixel_values.to(source_frames.device, dtype=source_frames.dtype)
        image_embeds = self.image_encoder(pixel_values).image_embeds
        return image_embeds.reshape(batch_size, num_frames, -1)

    def _encode_vae_video(self, source_frames: torch.Tensor) -> torch.Tensor:
        batch_size, num_frames, channels, height, width = source_frames.shape
        flat_frames = source_frames.reshape(batch_size * num_frames, channels, height, width)
        flat_frames = flat_frames * 2.0 - 1.0
        vae_input = flat_frames.to(device=source_frames.device, dtype=self.vae.dtype)
        latents = self.vae.encode(vae_input).latent_dist.mode()
        latents = latents.to(dtype=source_frames.dtype)
        return latents.reshape(batch_size, num_frames, *latents.shape[1:])

    def _build_added_time_ids(self, batch_size: int, *, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        if hasattr(self.pipe, "_get_add_time_ids"):
            add_time_ids = self.pipe._get_add_time_ids(
                7,
                127,
                self.noise_aug_strength,
                dtype,
                batch_size,
                1,
                False,
            )
            return add_time_ids.to(device)
        return torch.zeros(batch_size, 3, dtype=dtype, device=device)

    def forward(self, source_frames: torch.Tensor) -> torch.Tensor:
        batch_size, num_frames, _, height, width = source_frames.shape
        device = source_frames.device

        video_embeddings = self._encode_video_embeddings(source_frames)
        video_latents = self._encode_vae_video(source_frames)
        latents = torch.zeros_like(video_latents)

        timestep: torch.Tensor | int = 0
        if hasattr(self.scheduler, "set_timesteps"):
            self.scheduler.set_timesteps(1, device=device)
            scheduler_timesteps = getattr(self.scheduler, "timesteps", None)
            if scheduler_timesteps is not None and len(scheduler_timesteps) > 0:
                timestep = scheduler_timesteps[0]

        if hasattr(self.scheduler, "scale_model_input"):
            latent_model_input = self.scheduler.scale_model_input(latents, timestep)
        else:
            latent_model_input = latents
        latent_model_input = torch.cat([latent_model_input, video_latents], dim=2)

        added_time_ids = self._build_added_time_ids(batch_size, dtype=video_embeddings.dtype, device=device)
        noise_pred = self.unet(
            latent_model_input,
            timestep,
            encoder_hidden_states=video_embeddings,
            added_time_ids=added_time_ids,
            return_dict=False,
        )[0]

        flat_noise = noise_pred.reshape(batch_size * num_frames, noise_pred.shape[2], noise_pred.shape[3], noise_pred.shape[4])
        depth = self.depth_head(flat_noise)
        depth = F.interpolate(depth, size=(height, width), mode="bilinear", align_corners=False)
        depth = depth.reshape(batch_size, num_frames, 1, height, width)
        return F.softplus(depth) + 1e-5


def build_trainable_depthcrafter_predictor(
    *,
    unet_path: str,
    pre_train_path: str,
    torch_dtype: torch.dtype = torch.float32,
) -> TrainableDepthCrafterPredictor:
    unet = DiffusersUNetSpatioTemporalConditionModelDepthCrafter.from_pretrained(
        unet_path,
        low_cpu_mem_usage=True,
        torch_dtype=torch_dtype,
    )
    pipe = DepthCrafterPipeline.from_pretrained(
        pre_train_path,
        unet=unet,
        torch_dtype=torch_dtype,
        variant="fp16" if torch_dtype == torch.float16 else None,
    )
    return TrainableDepthCrafterPredictor(pipe=pipe)


class JointTrainableDepthBranch(nn.Module):
    def __init__(self, depth_predictor: nn.Module):
        super().__init__()
        self.depth_predictor = depth_predictor

    def forward(self, source_frames: torch.Tensor) -> torch.Tensor:
        pred_depth = self.depth_predictor(source_frames)
        if pred_depth.ndim != 5:
            raise ValueError(f"predicted depth must be 5D [B, T, 1, H, W], got shape {tuple(pred_depth.shape)}")
        return pred_depth.to(dtype=source_frames.dtype)


def compute_source_depth_loss(*, pred_depth: torch.Tensor, source_depth_gt: torch.Tensor) -> torch.Tensor:
    if pred_depth.shape != source_depth_gt.shape:
        raise ValueError(
            f"predicted depth and source_depth_gt must match exactly, got {tuple(pred_depth.shape)} vs {tuple(source_depth_gt.shape)}"
        )
    return torch.nn.functional.l1_loss(pred_depth.float(), source_depth_gt.float())
