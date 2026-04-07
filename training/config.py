from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Stage1RigDataConfig:
    data_root: Path
    clip_length: int = 16
    output_size: tuple[int, int] = (384, 672)
    geometry_size: tuple[int, int] | None = None
    allowed_targets: tuple[str, ...] = ("cross_left", "cross_right")
    fixed_target: str | None = None
    max_items: int | None = None
    start_index: int | None = None
    uuid_allowlist_json: Path | None = None
    prior_mode: str = "lidar"
    lidar_cache_root: Path | None = None
    depthcrafter_cache_root: Path | None = None
    depthcrafter_prior_prob: float = 0.5
