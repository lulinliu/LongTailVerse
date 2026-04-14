from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from training.config_frontwide_dualmemory import FrontwideDualMemoryDataConfig
from training.geometry_rig import (
    _raw_camera_intrinsics,
    _scaled_intrinsics,
    _sensor_to_vehicle,
    aligned_lidar_indices_for_source,
    max_start_index_for_clip,
    read_video_clip,
    render_lidar_depth_clip,
)
from training.pose_conditioning import build_target_pose_embedding
from training.rig_dualmemory_metadata import TARGET_IDS, build_frontwide_dualmemory_metadata
from training.rig_parquet import discover_uuid_dirs, filter_uuid_dirs, load_uuid_allowlist


def _read_timestamps(path: Path) -> np.ndarray:
    import pandas as pd

    return pd.read_parquet(path)["timestamp"].to_numpy(dtype=np.int64)


def _aligned_target_indices(source_ts: np.ndarray, target_ts: np.ndarray, source_indices: list[int]) -> list[int]:
    return [int(np.argmin(np.abs(target_ts - source_ts[idx]))) for idx in source_indices]


def _camera_intrinsics_matrix(*, uuid_dir: Path, camera_name: str, intrinsics_path: Path, output_size: tuple[int, int]) -> torch.Tensor:
    scaled = _scaled_intrinsics(
        _raw_camera_intrinsics(uuid_dir, camera_name, intrinsics_path=intrinsics_path),
        output_size,
    )
    return torch.tensor(
        [
            [scaled["fx"], 0.0, scaled["cx"]],
            [0.0, scaled["fy"], scaled["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
    )


def _relative_extrinsics(*, uuid_dir: Path, source_camera_name: str, source_extrinsics_path: Path, target_camera_name: str, target_extrinsics_path: Path) -> torch.Tensor:
    source_to_vehicle = torch.from_numpy(
        _sensor_to_vehicle(uuid_dir, source_camera_name, extrinsics_path=source_extrinsics_path)
    ).float()
    target_to_vehicle = torch.from_numpy(
        _sensor_to_vehicle(uuid_dir, target_camera_name, extrinsics_path=target_extrinsics_path)
    ).float()
    return torch.linalg.inv(target_to_vehicle) @ source_to_vehicle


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
        target_memory_positions = [
            target_start_offset + offset * self.config.target_stride
            for offset in range(self.config.target_clip_length)
        ]
        target_source_indices = [source_indices[position] for position in target_memory_positions]
        target_indices = _aligned_target_indices(source_ts, target_ts, target_source_indices)

        source_frames = read_video_clip(metadata.source.video_path, source_indices, self.config.output_size)
        source_frames_geometry = read_video_clip(
            metadata.source.video_path,
            source_indices,
            self.config.geometry_output_size,
        )
        target_frames = read_video_clip(
            metadata.targets[target_camera].video_path,
            target_indices,
            self.config.output_size,
        )
        source_lidar_indices = aligned_lidar_indices_for_source(metadata, source_indices)
        target_lidar_indices = aligned_lidar_indices_for_source(metadata, target_source_indices)
        source_depth_gt = render_lidar_depth_clip(
            uuid_dir=metadata.uuid_dir,
            camera_name=metadata.source.camera_name,
            lidar_indices=source_lidar_indices,
            output_size=self.config.geometry_output_size,
            intrinsics_path=metadata.source.intrinsics_path,
            extrinsics_path=metadata.source.extrinsics_path,
        )
        target_depth_gt = render_lidar_depth_clip(
            uuid_dir=metadata.uuid_dir,
            camera_name=metadata.targets[target_camera].camera_name,
            lidar_indices=target_lidar_indices,
            output_size=self.config.geometry_output_size,
            intrinsics_path=metadata.targets[target_camera].intrinsics_path,
            extrinsics_path=metadata.targets[target_camera].extrinsics_path,
        )
        relative_extrinsics = _relative_extrinsics(
            uuid_dir=metadata.uuid_dir,
            source_camera_name=metadata.source.camera_name,
            source_extrinsics_path=metadata.source.extrinsics_path,
            target_camera_name=metadata.targets[target_camera].camera_name,
            target_extrinsics_path=metadata.targets[target_camera].extrinsics_path,
        )
        target_intrinsics = _camera_intrinsics_matrix(
            uuid_dir=metadata.uuid_dir,
            camera_name=metadata.targets[target_camera].camera_name,
            intrinsics_path=metadata.targets[target_camera].intrinsics_path,
            output_size=self.config.output_size,
        )
        target_pose_embedding = build_target_pose_embedding(
            relative_extrinsics.unsqueeze(0),
            target_intrinsics.unsqueeze(0),
        ).squeeze(0)

        return {
            "uuid": metadata.uuid,
            "target_camera": target_camera,
            "target_camera_id": TARGET_IDS[target_camera],
            "source_indices": source_indices,
            "target_source_indices": target_source_indices,
            "target_memory_positions": target_memory_positions,
            "target_indices": target_indices,
            "source_frames": source_frames,
            "source_frames_geometry": source_frames_geometry,
            "target_frames": target_frames,
            "source_depth_gt": source_depth_gt,
            "target_depth_gt": target_depth_gt,
            "target_pose_embedding": target_pose_embedding,
        }
