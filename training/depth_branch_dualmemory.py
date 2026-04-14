from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from DepthCrafter.depthcrafter.depth_crafter_ppl import DepthCrafterPipeline
from DepthCrafter.depthcrafter.unet import DiffusersUNetSpatioTemporalConditionModelDepthCrafter


class TrainableDepthCrafterPredictor(nn.Module):
    def __init__(
        self,
        pipe: nn.Module,
        *,
        noise_aug_strength: float = 0.02,
        num_inference_steps: int = 1,
        decode_chunk_size: int = 8,
        near: float = 1e-5,
        far: float = 1e4,
    ):
        super().__init__()
        self.pipe = pipe
        self.unet = pipe.unet
        self.vae = pipe.vae
        self.image_encoder = pipe.image_encoder
        self.feature_extractor = pipe.feature_extractor
        self.scheduler = pipe.scheduler
        self.noise_aug_strength = noise_aug_strength
        self.num_inference_steps = num_inference_steps
        self.decode_chunk_size = decode_chunk_size
        self.near = near
        self.far = far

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

    def _normalize_decoded_depth(self, decoded_frames: torch.Tensor) -> torch.Tensor:
        depth = decoded_frames.mean(dim=1)
        depth_min = depth.amin(dim=(1, 2, 3), keepdim=True)
        depth_max = depth.amax(dim=(1, 2, 3), keepdim=True)
        depth = (depth - depth_min) / (depth_max - depth_min + 1e-6)
        depth = torch.clamp(depth * 3900.0, min=1e-5)
        depth = 10000.0 / depth
        return depth.clamp(min=self.near, max=self.far).unsqueeze(2)

    def forward(self, source_frames: torch.Tensor) -> torch.Tensor:
        batch_size, num_frames, _, height, width = source_frames.shape
        device = source_frames.device

        if hasattr(self.pipe, "check_inputs"):
            self.pipe.check_inputs(source_frames[0], height, width)

        video = source_frames.float()
        video_model_space = video * 2.0 - 1.0
        video_embeddings = self._encode_video_embeddings(video_model_space)

        noise = torch.randn_like(video_model_space)
        video_noisy = video_model_space + self.noise_aug_strength * noise

        vae_force_upcast = bool(getattr(getattr(self.vae, "config", None), "force_upcast", False))
        needs_upcasting = self.vae.dtype == torch.float16 and vae_force_upcast
        if needs_upcasting:
            self.vae.to(dtype=torch.float32)

        video_latents = self._encode_vae_video(video_noisy.to(device=device, dtype=self.vae.dtype))
        video_latents = video_latents.to(dtype=video_embeddings.dtype)

        if needs_upcasting:
            self.vae.to(dtype=torch.float16)

        added_time_ids = self._build_added_time_ids(batch_size, dtype=video_embeddings.dtype, device=device)

        if hasattr(self.scheduler, "set_timesteps"):
            self.scheduler.set_timesteps(self.num_inference_steps, device=device)
            timesteps = list(getattr(self.scheduler, "timesteps", []))
        else:
            timesteps = [torch.tensor(0, device=device)]
        if not timesteps:
            timesteps = [torch.tensor(0, device=device)]

        if hasattr(self.pipe, "prepare_latents"):
            latents = self.pipe.prepare_latents(
                batch_size,
                num_frames,
                self.unet.config.in_channels,
                height,
                width,
                video_embeddings.dtype,
                device,
                None,
                None,
            )
        else:
            latents = torch.zeros_like(video_latents)

        for timestep in timesteps:
            if hasattr(self.scheduler, "scale_model_input"):
                latent_model_input = self.scheduler.scale_model_input(latents, timestep)
            else:
                latent_model_input = latents
            latent_model_input = torch.cat([latent_model_input, video_latents], dim=2)
            noise_pred = self.unet(
                latent_model_input,
                timestep,
                encoder_hidden_states=video_embeddings,
                added_time_ids=added_time_ids,
                return_dict=False,
            )[0]
            if hasattr(self.scheduler, "step"):
                latents = self.scheduler.step(noise_pred, timestep, latents).prev_sample
            else:
                latents = noise_pred

        decoded_frames = self.pipe.decode_latents(latents, num_frames, self.decode_chunk_size)
        depth = self._normalize_decoded_depth(decoded_frames)
        if depth.shape[-2:] != (height, width):
            flat_depth = depth.reshape(batch_size * num_frames, 1, depth.shape[-2], depth.shape[-1])
            flat_depth = F.interpolate(flat_depth, size=(height, width), mode="bilinear", align_corners=False)
            depth = flat_depth.reshape(batch_size, num_frames, 1, height, width)
        return depth.to(dtype=source_frames.dtype)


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
