from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class FrontwideDualMemoryDataConfig:
    data_root: Path
    memory_length: int = 64
    memory_stride: int = 2
    target_clip_length: int = 16
    target_stride: int = 2
    output_size: tuple[int, int] = (384, 672)
    geometry_output_size: tuple[int, int] = (128, 192)
    allowed_targets: tuple[str, ...] = ("front_left", "front_right")
    fixed_target: str | None = None
    max_items: int | None = None
    start_index: int | None = None
    uuid_allowlist_json: Path | None = None
