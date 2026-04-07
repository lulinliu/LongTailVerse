from __future__ import annotations

from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from training.config_frontwide_dualmemory import FrontwideDualMemoryDataConfig
from training.geometry_rig import max_start_index_for_clip, read_video_clip
from training.rig_dualmemory_metadata import TARGET_IDS, build_frontwide_dualmemory_metadata
from training.rig_parquet import discover_uuid_dirs, filter_uuid_dirs, load_uuid_allowlist


def _read_timestamps(path: Path) -> np.ndarray:
    import pandas as pd

    return pd.read_parquet(path)["timestamp"].to_numpy(dtype=np.int64)


def _aligned_target_indices(source_ts: np.ndarray, target_ts: np.ndarray, source_indices: list[int]) -> list[int]:
    return [int(np.argmin(np.abs(target_ts - source_ts[idx]))) for idx in source_indices]


class FrontwideDualMemoryDataset(Dataset):
    def __init__(self, config: FrontwideDualMemoryDataConfig, uuid_dirs: list[Path] | None = None):
        self.config = config
        if uuid_dirs is None:
            uuid_dirs = discover_uuid_dirs(config.data_root)
        uuid_dirs = filter_uuid_dirs(uuid_dirs, load_uuid_allowlist(config.uuid_allowlist_json))
        if config.max_items is not None:
            uuid_dirs = uuid_dirs[: config.max_items]
        self.uuid_dirs = uuid_dirs

    def __len__(self) -> int:
        return len(self.uuid_dirs)

    def _choose_target(self, idx: int) -> str:
        if self.config.fixed_target is not None:
            return self.config.fixed_target
        return self.config.allowed_targets[idx % len(self.config.allowed_targets)]

    def _choose_start_index(self, source_frame_count: int) -> int:
        max_window_start = source_frame_count - ((self.config.memory_length - 1) * self.config.memory_stride + 1)
        if max_window_start < 0:
            raise ValueError(
                f"memory window exceeds source sequence length: "
                f"memory_length={self.config.memory_length}, memory_stride={self.config.memory_stride}, "
                f"source_frame_count={source_frame_count}"
            )
        if self.config.start_index is not None:
            if not 0 <= self.config.start_index <= max_window_start:
                raise ValueError(f"start_index {self.config.start_index} out of range [0, {max_window_start}]")
            return self.config.start_index
        if max_window_start == 0:
            return 0
        return int(np.random.randint(0, max_window_start + 1))

    def __getitem__(self, idx: int) -> dict:
        uuid_dir = self.uuid_dirs[idx]
        metadata = build_frontwide_dualmemory_metadata(uuid_dir)
        target_camera = self._choose_target(idx)

        source_ts = _read_timestamps(metadata.source.timestamps_path)
        target_ts = _read_timestamps(metadata.targets[target_camera].timestamps_path)
        start_index = self._choose_start_index(len(source_ts))

        source_indices = [
            start_index + offset * self.config.memory_stride for offset in range(self.config.memory_length)
        ]
        target_start_offset = (self.config.memory_length - self.config.target_clip_length) // 2
        target_source_indices = [
            source_indices[target_start_offset + offset * self.config.target_stride]
            for offset in range(self.config.target_clip_length)
        ]
        target_indices = _aligned_target_indices(source_ts, target_ts, target_source_indices)

        source_frames = read_video_clip(metadata.source.video_path, source_indices, self.config.output_size)
        target_frames = read_video_clip(
            metadata.targets[target_camera].video_path,
            target_indices,
            self.config.output_size,
        )

        return {
            "uuid": metadata.uuid,
            "target_camera": target_camera,
            "target_camera_id": TARGET_IDS[target_camera],
            "source_indices": source_indices,
            "target_source_indices": target_source_indices,
            "target_indices": target_indices,
            "source_frames": source_frames,
            "target_frames": target_frames,
        }
