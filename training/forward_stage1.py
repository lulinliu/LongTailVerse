from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from einops import rearrange

from training.config import Stage1RigDataConfig
from training.dataset_rig_stage1 import Stage1RigDataset
from training.freeze import apply_stage1_freeze
from training.rig_parquet import discover_uuid_dirs


@dataclass
class Stage1TrainingComponents:
    pipeline: Any
    tokenizer: Any
    text_encoder: Any
    vae: Any
    transformer: Any
    train_transformer: Any | None
    scheduler: Any
    device: torch.device
    weight_dtype: torch.dtype


def format_stage1_prompts(target_cameras: list[str]) -> list[str]:
    return [f"driving scene viewed from {camera_name} camera" for camera_name in target_cameras]


def pick_weight_dtype(device: torch.device) -> torch.dtype:
    return torch.bfloat16 if device.type == "cuda" else torch.float32


def load_stage1_components(
    model_name: str,
    transformer_path: str,
    device: str | torch.device,
    weight_dtype: torch.dtype | None = None,
) -> Stage1TrainingComponents:
    from diffusers import CogVideoXDDIMScheduler
    from transformers import T5EncoderModel, T5Tokenizer

    from models.autoencoder_magvit import AutoencoderKLCogVideoX
    from models.crosstransformer3d import CrossTransformer3DModel
    from models.pipeline_trajectorycrafter import TrajCrafter_Pipeline, resize_mask

    del resize_mask

    device = torch.device(device)
    weight_dtype = weight_dtype or pick_weight_dtype(device)

    tokenizer = T5Tokenizer.from_pretrained(model_name, subfolder="tokenizer")
    text_encoder = T5EncoderModel.from_pretrained(
        model_name,
        subfolder="text_encoder",
        torch_dtype=weight_dtype,
    ).to(device)
    vae = AutoencoderKLCogVideoX.from_pretrained(model_name, subfolder="vae").to(device, dtype=weight_dtype)
    transformer = CrossTransformer3DModel.from_pretrained(transformer_path).to(device, dtype=weight_dtype)
    scheduler = CogVideoXDDIMScheduler.from_pretrained(model_name, subfolder="scheduler")

    pipeline = TrajCrafter_Pipeline(
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        vae=vae,
        transformer=transformer,
        scheduler=scheduler,
    ).to(device)
    return Stage1TrainingComponents(
        pipeline=pipeline,
        tokenizer=tokenizer,
        text_encoder=text_encoder,
        vae=vae,
        transformer=transformer,
        train_transformer=None,
        scheduler=scheduler,
        device=device,
        weight_dtype=weight_dtype,
    )


def _batch_videos_to_model_space(frames: torch.Tensor) -> torch.Tensor:
    return rearrange(frames, "b t c h w -> b c t h w") * 2.0 - 1.0


def _encode_video_latents(pipeline, video: torch.Tensor, sample_mode: str) -> torch.Tensor:
    bs = 1
    latent_chunks = []
    for start in range(0, video.shape[0], bs):
        video_chunk = video[start : start + bs].to(device=pipeline.device, dtype=pipeline.vae.dtype)
        posterior = pipeline.vae.encode(video_chunk)[0]
        if sample_mode == "sample":
            latents = posterior.sample()
        else:
            latents = posterior.mode()
        latent_chunks.append(latents)
    latents = torch.cat(latent_chunks, dim=0) * pipeline.vae.config.scaling_factor
    return rearrange(latents, "b c f h w -> b f c h w")


def _prepare_reference_latents(components: Stage1TrainingComponents, source_frames: torch.Tensor) -> torch.Tensor:
    reference = _batch_videos_to_model_space(source_frames)
    max_reference_frames = min(reference.shape[2], 10)
    reference = reference[:, :, :max_reference_frames]
    return _encode_video_latents(components.pipeline, reference, sample_mode="sample").to(
        device=components.device,
        dtype=components.weight_dtype,
    )


def _prepare_inpaint_latents(
    components: Stage1TrainingComponents,
    warp_render: torch.Tensor,
    warp_mask: torch.Tensor,
) -> torch.Tensor:
    from models.pipeline_trajectorycrafter import resize_mask

    pipeline = components.pipeline
    device = components.device
    dtype = components.weight_dtype
    batch_size, _, _, height, width = warp_render.shape

    cond_video = rearrange(warp_render, "b t c h w -> b c t h w")
    mask_video = rearrange((1.0 - warp_mask) * 255.0, "b t c h w -> b c t h w")

    init_video = pipeline.image_processor.preprocess(
        rearrange(cond_video, "b c f h w -> (b f) c h w"),
        height=height,
        width=width,
    )
    init_video = rearrange(init_video, "(b f) c h w -> b c f h w", b=batch_size)

    mask_condition = pipeline.mask_processor.preprocess(
        rearrange(mask_video, "b c f h w -> (b f) c h w"),
        height=height,
        width=width,
    ).to(dtype=torch.float32)
    mask_condition = rearrange(mask_condition, "(b f) c h w -> b c f h w", b=batch_size)

    mask_condition_tile = torch.tile(mask_condition, [1, 3, 1, 1, 1])
    masked_video = init_video * (mask_condition_tile < 0.5) + torch.ones_like(init_video) * (mask_condition_tile > 0.5) * -1

    _, masked_video_latents = pipeline.prepare_mask_latents(
        None,
        masked_video,
        batch_size=batch_size,
        height=height,
        width=width,
        dtype=dtype,
        device=device,
        generator=None,
        do_classifier_free_guidance=False,
        noise_aug_strength=0.0,
    )

    mask_latents = resize_mask(1 - mask_condition, masked_video_latents)
    mask_latents = mask_latents.to(masked_video_latents.device) * pipeline.vae.config.scaling_factor
    mask_input = rearrange(mask_latents, "b c f h w -> b f c h w")
    masked_video_latents_input = rearrange(masked_video_latents, "b c f h w -> b f c h w")
    return torch.cat([mask_input, masked_video_latents_input], dim=2).to(dtype)


def stage1_transformer_for_forward(components: Stage1TrainingComponents):
    return components.train_transformer or components.transformer


def compute_stage1_loss(
    components: Stage1TrainingComponents,
    batch: dict,
) -> tuple[torch.Tensor, dict[str, float]]:
    pipeline = components.pipeline
    device = components.device
    dtype = components.weight_dtype

    source_frames = batch["source_frames"].to(device)
    target_frames = batch["target_frames"].to(device)
    warp_render = batch["warp_render"].to(device)
    warp_mask = batch["warp_mask"].to(device)

    prompt_embeds, _ = pipeline.encode_prompt(
        prompt=format_stage1_prompts(batch["target_camera"]),
        do_classifier_free_guidance=False,
        num_videos_per_prompt=1,
        device=device,
        dtype=dtype,
    )

    target_video = _batch_videos_to_model_space(target_frames)
    batch_size, _, video_length, height, width = target_video.shape
    timesteps = torch.randint(
        0,
        pipeline.scheduler.config.num_train_timesteps,
        (batch_size,),
        device=device,
        dtype=torch.long,
    )

    latents, noise, video_latents = pipeline.prepare_latents(
        batch_size=batch_size,
        num_channels_latents=pipeline.vae.config.latent_channels,
        height=height,
        width=width,
        video_length=video_length,
        dtype=dtype,
        device=device,
        generator=None,
        latents=None,
        video=target_video,
        timestep=timesteps,
        is_strength_max=False,
        return_noise=True,
        return_video_latents=True,
    )

    reference_latents = _prepare_reference_latents(components, source_frames)
    inpaint_latents = _prepare_inpaint_latents(components, warp_render, warp_mask)

    image_rotary_emb = (
        pipeline._prepare_rotary_positional_embeddings(height, width, latents.size(1), device)
        if pipeline.transformer.config.use_rotary_positional_embeddings
        else None
    )

    noise_pred = stage1_transformer_for_forward(components)(
        hidden_states=latents,
        encoder_hidden_states=prompt_embeds,
        timestep=timesteps,
        inpaint_latents=inpaint_latents,
        cross_latents=reference_latents,
        image_rotary_emb=image_rotary_emb,
        return_dict=False,
    )[0]

    if pipeline.scheduler.config.prediction_type == "epsilon":
        target = noise
    elif pipeline.scheduler.config.prediction_type == "v_prediction":
        target = pipeline.scheduler.get_velocity(video_latents, noise, timesteps)
    else:
        raise ValueError(f"unsupported prediction type: {pipeline.scheduler.config.prediction_type}")

    loss = torch.nn.functional.mse_loss(noise_pred.float(), target.float())
    return loss, {"loss": float(loss.detach().cpu())}


def build_smoke_batch(dataset: Stage1RigDataset) -> dict:
    item = dataset[0]
    return {
        "source_frames": item["source_frames"].unsqueeze(0),
        "target_frames": item["target_frames"].unsqueeze(0),
        "warp_render": item["warp_render"].unsqueeze(0),
        "warp_mask": item["warp_mask"].unsqueeze(0),
        "target_camera": [item["target_camera"]],
    }


def main():
    parser = argparse.ArgumentParser(description="Run a one-step stage-1 forward/loss smoke test.")
    parser.add_argument("--data-root", type=Path, default=Path("/scratch/project/prj-02-phai-lab/lulin/longtail/data_10chunk/by_uuid"))
    parser.add_argument("--model-name", type=str, default="/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/checkpoints/CogVideoX-Fun-V1.1-5b-InP")
    parser.add_argument("--transformer-path", type=str, default="/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/checkpoints/TrajectoryCrafter")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--clip-length", type=int, default=8)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=672)
    args = parser.parse_args()

    config = Stage1RigDataConfig(
        data_root=args.data_root,
        clip_length=args.clip_length,
        output_size=(args.height, args.width),
        fixed_target="cross_left",
        max_items=1,
    )
    dataset = Stage1RigDataset(config=config, uuid_dirs=discover_uuid_dirs(args.data_root)[:1])
    batch = build_smoke_batch(dataset)

    components = load_stage1_components(
        model_name=args.model_name,
        transformer_path=args.transformer_path,
        device=args.device,
    )
    trainable = apply_stage1_freeze(components.transformer)
    loss, logs = compute_stage1_loss(components, batch)
    print({"loss": logs["loss"], "trainable_count": len(trainable), "device": str(components.device)})


if __name__ == "__main__":
    main()
