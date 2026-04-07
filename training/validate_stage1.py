from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import numpy as np


def _to_uint8(frames):
    array = frames.detach().cpu().numpy()
    array = np.clip(array, 0.0, 1.0)
    return (array * 255.0).astype(np.uint8)


def save_stage1_preview(batch: dict, output_dir: Path, step: int, fps: int = 4) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)

    source = _to_uint8(batch["source_frames"][0]).transpose(0, 2, 3, 1)
    warp = _to_uint8(batch["warp_render"][0]).transpose(0, 2, 3, 1)
    target = _to_uint8(batch["target_frames"][0]).transpose(0, 2, 3, 1)
    mask = _to_uint8(batch["warp_mask"][0].repeat(1, 3, 1, 1)).transpose(0, 2, 3, 1)

    frames = [np.concatenate([source[i], warp[i], target[i], mask[i]], axis=1) for i in range(source.shape[0])]
    preview_path = output_dir / f"stage1_preview_step_{step:06d}.mp4"
    imageio.mimwrite(preview_path, frames, fps=fps)
    return preview_path
