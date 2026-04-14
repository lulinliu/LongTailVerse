from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
import torch.nn.functional as F

from models.infer import DepthCrafterDemo
from training.cache_sharding import select_shard
from training.depthcrafter_cache import depthcrafter_cache_file, save_depthcrafter_depth_sequence
from training.geometry_rig import read_video_clip, source_frame_count
from training.rig_parquet import build_stage1_metadata, discover_uuid_dirs, filter_uuid_dirs, load_uuid_allowlist

_DEPTHCRAFTER_SPATIAL_MULTIPLE = 64


def build_depthcrafter_cache_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build full-sequence aligned front-view DepthCrafter caches for B0 training.")
    parser.add_argument("--data-root", type=Path, default=Path("/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid"))
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--uuid-allowlist-json", type=Path, default=Path("/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/qwen_frontwide_filter_simplecalib/merged/kept_uuids.json"))
    parser.add_argument("--model-unet-path", type=str, default="/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/checkpoints/DepthCrafter")
    parser.add_argument("--model-pretrain-path", type=str, default="/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/checkpoints/stable-video-diffusion-img2vid")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cpu-offload", type=str, choices=("model", "sequential", "none"), default="model")
    parser.add_argument("--height", type=int, default=576)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--depth-inference-steps", type=int, default=5)
    parser.add_argument("--depth-guidance-scale", type=float, default=1.0)
    parser.add_argument("--near", type=float, default=0.0001)
    parser.add_argument("--far", type=float, default=10000.0)
    parser.add_argument("--window-size", type=int, default=110)
    parser.add_argument("--overlap", type=int, default=25)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def _cpu_offload_arg(value: str) -> str | None:
    return None if value == "none" else value


def depthcrafter_inference_size(output_size: tuple[int, int]) -> tuple[int, int]:
    return tuple(
        int(math.ceil(size / _DEPTHCRAFTER_SPATIAL_MULTIPLE) * _DEPTHCRAFTER_SPATIAL_MULTIPLE)
        for size in output_size
    )


def _pad_source_frames_for_depthcrafter(
    source_frames: torch.Tensor,
    inference_size: tuple[int, int],
) -> torch.Tensor:
    infer_h, infer_w = inference_size
    height, width = source_frames.shape[-2:]
    pad_h = infer_h - height
    pad_w = infer_w - width
    if pad_h < 0 or pad_w < 0:
        raise ValueError(
            f"inference_size {inference_size} must be greater than or equal to source frame size {(height, width)}"
        )
    if pad_h == 0 and pad_w == 0:
        return source_frames
    return F.pad(source_frames, (0, pad_w, 0, pad_h), mode="replicate")


def build_cache_for_uuid(
    uuid_dir: Path,
    output_size: tuple[int, int],
    depth_estimater: DepthCrafterDemo,
    cache_root: Path,
    depth_inference_steps: int,
    depth_guidance_scale: float,
    near: float,
    far: float,
    window_size: int,
    overlap: int,
    overwrite: bool,
) -> Path:
    metadata = build_stage1_metadata(uuid_dir)
    frame_count = source_frame_count(metadata)
    source_indices = list(range(frame_count))
    inference_size = depthcrafter_inference_size(output_size)
    cache_path = depthcrafter_cache_file(
        cache_root=cache_root,
        uuid=metadata.uuid,
        output_size=output_size,
    )
    if cache_path.exists() and not overwrite:
        return cache_path

    source_frames = read_video_clip(
        metadata.source.video_path,
        source_indices,
        output_size,
    )
    source_frames = _pad_source_frames_for_depthcrafter(source_frames, inference_size)
    source_frames_np = source_frames.permute(0, 2, 3, 1).cpu().numpy()
    source_depth = depth_estimater.infer(
        source_frames_np,
        near,
        far,
        depth_inference_steps,
        depth_guidance_scale,
        window_size=window_size,
        overlap=overlap,
    ).float()
    expected_shape = (frame_count, 1, inference_size[0], inference_size[1])
    if tuple(source_depth.shape) != expected_shape:
        raise ValueError(
            f"DepthCrafter output shape mismatch for {metadata.uuid}: "
            f"expected {expected_shape}, got {tuple(source_depth.shape)}"
        )
    source_depth = source_depth[:, :, : output_size[0], : output_size[1]].contiguous()

    return save_depthcrafter_depth_sequence(
        cache_root=cache_root,
        uuid=metadata.uuid,
        output_size=output_size,
        source_indices=source_indices,
        depth_sequence=source_depth,
    )


def main() -> None:
    parser = build_depthcrafter_cache_parser()
    args = parser.parse_args()

    uuid_dirs = discover_uuid_dirs(args.data_root)
    uuid_dirs = filter_uuid_dirs(uuid_dirs, load_uuid_allowlist(args.uuid_allowlist_json))
    uuid_dirs = select_shard(uuid_dirs, num_shards=args.num_shards, shard_index=args.shard_index)
    if args.max_items is not None:
        uuid_dirs = uuid_dirs[: args.max_items]

    depth_estimater = DepthCrafterDemo(
        unet_path=args.model_unet_path,
        pre_train_path=args.model_pretrain_path,
        cpu_offload=_cpu_offload_arg(args.cpu_offload),
        device=args.device,
    )
    built = []
    output_size = (args.height, args.width)
    for uuid_dir in uuid_dirs:
        cache_path = build_cache_for_uuid(
            uuid_dir=uuid_dir,
            output_size=output_size,
            depth_estimater=depth_estimater,
            cache_root=args.cache_root,
            depth_inference_steps=args.depth_inference_steps,
            depth_guidance_scale=args.depth_guidance_scale,
            near=args.near,
            far=args.far,
            window_size=args.window_size,
            overlap=args.overlap,
            overwrite=args.overwrite,
        )
        built.append(str(cache_path))

    print({"count": len(built), "last_cache_path": built[-1] if built else None})


if __name__ == "__main__":
    main()
