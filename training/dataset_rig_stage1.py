from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from training.camera_ids import camera_name_to_id
from training.config import Stage1RigDataConfig
from training.depthcrafter_cache import choose_depthcrafter_prior, load_depthcrafter_depth_slice
from training.geometry_rig import (
    build_warp_and_mask,
    max_start_index_for_clip,
    read_video_clip,
    select_aligned_frame_triplets,
)
from training.lidar_depth_cache import load_lidar_depth_slice
from training.rig_parquet import (
    build_stage1_metadata,
    discover_uuid_dirs,
    filter_uuid_dirs,
    load_uuid_allowlist,
)


class Stage1RigDataset(Dataset):
    def __init__(self, config: Stage1RigDataConfig, uuid_dirs: list[Path] | None = None):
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

    def _geometry_size(self) -> tuple[int, int]:
        return self.config.geometry_size or self.config.output_size

    def _choose_start_index(self, metadata) -> int:
        if self.config.start_index is not None:
            return self.config.start_index
        max_start_index = max_start_index_for_clip(metadata, self.config.clip_length)
        if max_start_index == 0:
            return 0
        return int(torch.randint(0, max_start_index + 1, ()).item())

    def _load_lidar_depth(self, metadata, frame_triplets):
        return load_lidar_depth_slice(
            cache_root=self.config.lidar_cache_root,
            uuid=metadata.uuid,
            output_size=self._geometry_size(),
            start_index=frame_triplets.start_index,
            clip_length=self.config.clip_length,
            source_indices=frame_triplets.source_indices,
        )

    def _load_depthcrafter_depth(self, metadata, frame_triplets):
        return load_depthcrafter_depth_slice(
            cache_root=self.config.depthcrafter_cache_root,
            uuid=metadata.uuid,
            output_size=self._geometry_size(),
            start_index=frame_triplets.start_index,
            clip_length=self.config.clip_length,
            source_indices=frame_triplets.source_indices,
        )

    def _resolve_prior(self, metadata, target_camera_key, frame_triplets) -> tuple[str, object]:
        if self.config.prior_mode == "lidar":
            return ("lidar", self._load_lidar_depth(metadata, frame_triplets))
        if self.config.prior_mode == "depthcrafter":
            return ("depthcrafter", self._load_depthcrafter_depth(metadata, frame_triplets))
        if self.config.prior_mode == "mixed":
            use_depthcrafter = choose_depthcrafter_prior(
                uuid=metadata.uuid,
                target_camera=target_camera_key,
                source_indices=frame_triplets.source_indices,
                probability=self.config.depthcrafter_prior_prob,
            )
            if use_depthcrafter:
                return ("depthcrafter", self._load_depthcrafter_depth(metadata, frame_triplets))
            return ("lidar", self._load_lidar_depth(metadata, frame_triplets))
        raise ValueError(f"unsupported prior_mode: {self.config.prior_mode}")

    def __getitem__(self, idx: int) -> dict:
        uuid_dir = self.uuid_dirs[idx]
        metadata = build_stage1_metadata(uuid_dir)
        target_camera_key = self._choose_target(idx)
        start_index = self._choose_start_index(metadata)
        frame_triplets = select_aligned_frame_triplets(
            metadata=metadata,
            target_camera_key=target_camera_key,
            clip_length=self.config.clip_length,
            start_index=start_index,
        )

        source_frames = read_video_clip(
            metadata.source.video_path,
            frame_triplets.source_indices,
            self.config.output_size,
        )
        geometry_size = self._geometry_size()
        if geometry_size == self.config.output_size:
            source_frames_geometry = source_frames
        else:
            source_frames_geometry = read_video_clip(
                metadata.source.video_path,
                frame_triplets.source_indices,
                geometry_size,
            )
        target_frames = read_video_clip(
            metadata.targets[target_camera_key].video_path,
            frame_triplets.target_indices,
            self.config.output_size,
        )
        prior_source, source_depth_geometry = self._resolve_prior(metadata, target_camera_key, frame_triplets)
        warp_render, warp_mask = build_warp_and_mask(
            metadata=metadata,
            target_camera_key=target_camera_key,
            source_indices=frame_triplets.source_indices,
            lidar_indices=frame_triplets.lidar_indices,
            output_size=geometry_size,
            source_frames=source_frames_geometry,
            depth_clip=source_depth_geometry,
        )
        if geometry_size != self.config.output_size:
            source_depth = F.interpolate(
                source_depth_geometry,
                size=self.config.output_size,
                mode="bilinear",
                align_corners=False,
            )
            warp_render = F.interpolate(
                warp_render,
                size=self.config.output_size,
                mode="bilinear",
                align_corners=False,
            )
            warp_mask = F.interpolate(warp_mask, size=self.config.output_size, mode="nearest")
        else:
            source_depth = source_depth_geometry

        return {
            "uuid": metadata.uuid,
            "target_camera": target_camera_key,
            "start_index": frame_triplets.start_index,
            "prior_source": prior_source,
            "source_indices": frame_triplets.source_indices,
            "target_indices": frame_triplets.target_indices,
            "lidar_indices": frame_triplets.lidar_indices,
            "source_frames": source_frames,
            "target_frames": target_frames,
            "source_depth": source_depth,
            "warp_render": warp_render,
            "warp_mask": warp_mask,
            "target_camera_id": camera_name_to_id(target_camera_key),
        }
