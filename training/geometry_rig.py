from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import DracoPy
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from decord import VideoReader

from training.rig_parquet import Stage1RigMetadata


@dataclass(frozen=True)
class AlignedFrameTriplets:
    start_index: int
    source_indices: list[int]
    target_indices: list[int]
    lidar_indices: list[int]


@lru_cache(maxsize=256)
def _read_timestamps(path: str) -> np.ndarray:
    df = pd.read_parquet(path)
    return df["timestamp"].to_numpy(dtype=np.int64)


@lru_cache(maxsize=64)
def _read_lidar_table(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


@lru_cache(maxsize=64)
def _read_intrinsics_table(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


@lru_cache(maxsize=64)
def _read_extrinsics_table(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


@lru_cache(maxsize=32)
def _video_reader(path: str) -> VideoReader:
    return VideoReader(path)


def _quat_to_rot(qx: float, qy: float, qz: float, qw: float) -> np.ndarray:
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    qw, qx, qy, qz = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=np.float64,
    )


def _lookup_table_row(table: pd.DataFrame, uuid: str, name_field: str, item_name: str):
    if isinstance(table.index, pd.MultiIndex):
        try:
            return table.loc[(uuid, item_name)]
        except KeyError:
            return table.loc[(uuid, item_name.removesuffix("_undistorted"))]

    if "clip_id" in table.columns:
        filtered = table[(table["clip_id"] == uuid) & (table[name_field] == item_name)]
        if filtered.empty and item_name.endswith("_undistorted"):
            filtered = table[(table["clip_id"] == uuid) & (table[name_field] == item_name.removesuffix("_undistorted"))]
        if filtered.empty and f"source_{name_field}" in table.columns:
            filtered = table[(table["clip_id"] == uuid) & (table[f"source_{name_field}"] == item_name.removesuffix("_undistorted"))]
        if not filtered.empty:
            return filtered.iloc[0]

    raise KeyError(f"could not find {item_name} in {name_field}")


def _sensor_to_vehicle(uuid_dir: Path, sensor_name: str, extrinsics_path: Path | None = None) -> np.ndarray:
    path = extrinsics_path or (uuid_dir / "calibration/sensor_extrinsics/sensor_extrinsics.parquet")
    table = _read_extrinsics_table(str(path))
    row = _lookup_table_row(table, uuid_dir.name, "sensor_name", sensor_name)
    transform = np.eye(4, dtype=np.float64)
    transform[:3, :3] = _quat_to_rot(row.qx, row.qy, row.qz, row.qw)
    transform[:3, 3] = [row.x, row.y, row.z]
    return transform


def _raw_camera_intrinsics(uuid_dir: Path, camera_name: str, intrinsics_path: Path | None = None) -> dict[str, float]:
    path = intrinsics_path or (uuid_dir / "calibration/camera_intrinsics/camera_intrinsics.parquet")
    table = _read_intrinsics_table(str(path))
    row = _lookup_table_row(table, uuid_dir.name, "camera_name", camera_name)
    if "fx" in row.index and "fy" in row.index:
        focal_x = float(row["fx"])
        focal_y = float(row["fy"])
    else:
        focal_x = float(row["fw_poly_1"])
        focal_y = float(row["fw_poly_1"])
    return {
        "width": float(row.width),
        "height": float(row.height),
        "fx": focal_x,
        "fy": focal_y,
        "cx": float(row.cx),
        "cy": float(row.cy),
    }


def _scaled_intrinsics(raw_intrinsics: dict[str, float], output_size: tuple[int, int]) -> dict[str, float]:
    out_h, out_w = output_size
    scale_x = out_w / raw_intrinsics["width"]
    scale_y = out_h / raw_intrinsics["height"]
    return {
        "width": float(out_w),
        "height": float(out_h),
        "fx": raw_intrinsics["fx"] * scale_x,
        "fy": raw_intrinsics["fy"] * scale_y,
        "cx": raw_intrinsics["cx"] * scale_x,
        "cy": raw_intrinsics["cy"] * scale_y,
    }


def _strip_undistorted(camera_name: str) -> str:
    return camera_name.removesuffix("_undistorted")


def _lidar_mid_timestamps(uuid_dir: Path) -> np.ndarray:
    table = _read_lidar_table(str(uuid_dir / "lidar/lidar_top_360fov" / f"{uuid_dir.name}.lidar_top_360fov.parquet"))
    starts = table["spin_start_timestamp"].to_numpy(dtype=np.int64)
    ends = table["spin_end_timestamp"].to_numpy(dtype=np.int64)
    return ((starts + ends) // 2).astype(np.int64)


def source_frame_count(metadata: Stage1RigMetadata) -> int:
    return int(len(_read_timestamps(str(metadata.source.timestamps_path))))


def max_start_index_for_clip(metadata: Stage1RigMetadata, clip_length: int) -> int:
    frame_count = source_frame_count(metadata)
    if clip_length > frame_count:
        raise ValueError(
            f"clip_length {clip_length} exceeds source frame count {frame_count} for {metadata.uuid}"
        )
    return frame_count - clip_length


def aligned_lidar_indices_for_source(metadata: Stage1RigMetadata, source_indices: list[int]) -> list[int]:
    source_ts = _read_timestamps(str(metadata.source.timestamps_path))
    lidar_ts = _lidar_mid_timestamps(metadata.uuid_dir)
    return [int(np.argmin(np.abs(lidar_ts - source_ts[idx]))) for idx in source_indices]


def select_aligned_frame_triplets(
    metadata: Stage1RigMetadata,
    target_camera_key: str,
    clip_length: int,
    start_index: int = 0,
) -> AlignedFrameTriplets:
    source_ts = _read_timestamps(str(metadata.source.timestamps_path))
    target_ts = _read_timestamps(str(metadata.targets[target_camera_key].timestamps_path))
    max_start_index = max_start_index_for_clip(metadata, clip_length)
    if start_index < 0 or start_index > max_start_index:
        raise ValueError(
            f"start_index {start_index} is out of range for {metadata.uuid}: "
            f"valid range is [0, {max_start_index}] with clip_length={clip_length}"
        )

    end_index = start_index + clip_length
    source_indices = list(range(start_index, end_index))
    target_indices = [int(np.argmin(np.abs(target_ts - source_ts[idx]))) for idx in source_indices]
    lidar_indices = aligned_lidar_indices_for_source(metadata, source_indices)
    return AlignedFrameTriplets(
        start_index=start_index,
        source_indices=source_indices,
        target_indices=target_indices,
        lidar_indices=lidar_indices,
    )


def read_video_clip(video_path: Path, frame_indices: list[int], output_size: tuple[int, int]) -> torch.Tensor:
    reader = _video_reader(str(video_path))
    frames = reader.get_batch(frame_indices).asnumpy()
    tensor = torch.from_numpy(frames).permute(0, 3, 1, 2).float() / 255.0
    tensor = F.interpolate(tensor, size=output_size, mode="bilinear", align_corners=False)
    return tensor


def _decode_lidar_points(uuid_dir: Path, lidar_index: int) -> np.ndarray:
    table = _read_lidar_table(str(uuid_dir / "lidar/lidar_top_360fov" / f"{uuid_dir.name}.lidar_top_360fov.parquet"))
    encoded = table.iloc[lidar_index]["draco_encoded_pointcloud"]
    point_cloud = DracoPy.decode(encoded)
    return np.asarray(point_cloud.points, dtype=np.float32)


def _project_points_to_depth(
    points_lidar: np.ndarray,
    lidar_to_vehicle: np.ndarray,
    camera_to_vehicle: np.ndarray,
    intrinsics: dict[str, float],
) -> np.ndarray:
    points_h = np.concatenate(
        [points_lidar.astype(np.float64), np.ones((points_lidar.shape[0], 1), dtype=np.float64)],
        axis=1,
    )
    camera_from_lidar = np.linalg.inv(camera_to_vehicle) @ lidar_to_vehicle
    points_camera = (camera_from_lidar @ points_h.T).T[:, :3]

    valid = points_camera[:, 2] > 1e-3
    if not np.any(valid):
        return np.zeros((int(intrinsics["height"]), int(intrinsics["width"])), dtype=np.float32)

    points_camera = points_camera[valid]
    u = intrinsics["fx"] * points_camera[:, 0] / points_camera[:, 2] + intrinsics["cx"]
    v = intrinsics["fy"] * points_camera[:, 1] / points_camera[:, 2] + intrinsics["cy"]

    width = int(intrinsics["width"])
    height = int(intrinsics["height"])
    u_int = np.round(u).astype(np.int64)
    v_int = np.round(v).astype(np.int64)
    in_bounds = (u_int >= 0) & (u_int < width) & (v_int >= 0) & (v_int < height)
    u_int = u_int[in_bounds]
    v_int = v_int[in_bounds]
    depths = points_camera[in_bounds, 2].astype(np.float32)

    depth_flat = np.full(height * width, np.inf, dtype=np.float32)
    np.minimum.at(depth_flat, v_int * width + u_int, depths)
    depth = depth_flat.reshape(height, width)
    depth[~np.isfinite(depth)] = 0.0
    return depth


def render_lidar_depth_clip(
    uuid_dir: Path,
    camera_name: str,
    lidar_indices: list[int],
    output_size: tuple[int, int],
    intrinsics_path: Path | None = None,
    extrinsics_path: Path | None = None,
) -> torch.Tensor:
    raw_intrinsics = _raw_camera_intrinsics(uuid_dir, camera_name, intrinsics_path=intrinsics_path)
    intrinsics = _scaled_intrinsics(raw_intrinsics, output_size)
    lidar_to_vehicle = _sensor_to_vehicle(uuid_dir, "lidar_top_360fov")
    camera_to_vehicle = _sensor_to_vehicle(uuid_dir, camera_name, extrinsics_path=extrinsics_path)

    depth_maps = []
    for lidar_index in lidar_indices:
        points = _decode_lidar_points(uuid_dir, lidar_index)
        depth = _project_points_to_depth(points, lidar_to_vehicle, camera_to_vehicle, intrinsics)
        depth_maps.append(torch.from_numpy(depth).unsqueeze(0))
    return torch.stack(depth_maps, dim=0).float()


def _backproject_depth(depth_map: np.ndarray, intrinsics: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    height, width = depth_map.shape
    grid_x, grid_y = np.meshgrid(np.arange(width), np.arange(height))
    valid = depth_map > 0
    z = depth_map[valid]
    x = (grid_x[valid] - intrinsics["cx"]) / intrinsics["fx"] * z
    y = (grid_y[valid] - intrinsics["cy"]) / intrinsics["fy"] * z
    points = np.stack([x, y, z], axis=1).astype(np.float32)
    colors_index = np.stack([grid_y[valid], grid_x[valid]], axis=1)
    return points, colors_index


def _warp_source_frame(
    source_frame: torch.Tensor,
    depth_map: torch.Tensor,
    source_intrinsics: dict[str, float],
    target_intrinsics: dict[str, float],
    target_from_source: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    source_np = source_frame.permute(1, 2, 0).cpu().numpy()
    depth_np = depth_map.squeeze(0).cpu().numpy()
    points_source, color_indices = _backproject_depth(depth_np, source_intrinsics)

    if points_source.shape[0] == 0:
        height = int(target_intrinsics["height"])
        width = int(target_intrinsics["width"])
        return (
            torch.zeros((3, height, width), dtype=source_frame.dtype),
            torch.zeros((1, height, width), dtype=source_frame.dtype),
        )

    points_h = np.concatenate([points_source, np.ones((points_source.shape[0], 1), dtype=np.float32)], axis=1)
    points_target = (target_from_source @ points_h.T).T[:, :3]
    valid = points_target[:, 2] > 1e-3
    points_target = points_target[valid]
    color_indices = color_indices[valid]

    u = target_intrinsics["fx"] * points_target[:, 0] / points_target[:, 2] + target_intrinsics["cx"]
    v = target_intrinsics["fy"] * points_target[:, 1] / points_target[:, 2] + target_intrinsics["cy"]
    width = int(target_intrinsics["width"])
    height = int(target_intrinsics["height"])
    u_int = np.round(u).astype(np.int64)
    v_int = np.round(v).astype(np.int64)
    in_bounds = (u_int >= 0) & (u_int < width) & (v_int >= 0) & (v_int < height)
    u_int = u_int[in_bounds]
    v_int = v_int[in_bounds]
    depths = points_target[in_bounds, 2]
    colors = source_np[color_indices[in_bounds, 0], color_indices[in_bounds, 1]]

    order = np.argsort(depths)[::-1]
    render = np.zeros((height, width, 3), dtype=np.float32)
    mask = np.zeros((height, width, 1), dtype=np.float32)
    render[v_int[order], u_int[order]] = colors[order]
    mask[v_int[order], u_int[order], 0] = 1.0

    return (
        torch.from_numpy(render).permute(2, 0, 1),
        torch.from_numpy(mask).permute(2, 0, 1),
    )


def build_warp_and_mask(
    metadata: Stage1RigMetadata,
    target_camera_key: str,
    source_indices: list[int],
    lidar_indices: list[int],
    output_size: tuple[int, int],
    source_frames: torch.Tensor | None = None,
    depth_clip: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if source_frames is None:
        source_frames = read_video_clip(metadata.source.video_path, source_indices, output_size)
    if depth_clip is None:
        depth_clip = render_lidar_depth_clip(
            uuid_dir=metadata.uuid_dir,
            camera_name=metadata.source.camera_name,
            intrinsics_path=metadata.source.intrinsics_path,
            extrinsics_path=metadata.source.extrinsics_path,
            lidar_indices=lidar_indices,
            output_size=output_size,
        )

    source_name = metadata.source.camera_name
    target_name = metadata.targets[target_camera_key].camera_name
    source_intrinsics = _scaled_intrinsics(
        _raw_camera_intrinsics(metadata.uuid_dir, source_name, intrinsics_path=metadata.source.intrinsics_path),
        output_size,
    )
    target_intrinsics = _scaled_intrinsics(
        _raw_camera_intrinsics(
            metadata.uuid_dir,
            target_name,
            intrinsics_path=metadata.targets[target_camera_key].intrinsics_path,
        ),
        output_size,
    )
    source_to_vehicle = _sensor_to_vehicle(
        metadata.uuid_dir,
        source_name,
        extrinsics_path=metadata.source.extrinsics_path,
    )
    target_to_vehicle = _sensor_to_vehicle(
        metadata.uuid_dir,
        target_name,
        extrinsics_path=metadata.targets[target_camera_key].extrinsics_path,
    )
    target_from_source = np.linalg.inv(target_to_vehicle) @ source_to_vehicle

    renders = []
    masks = []
    for frame, depth in zip(source_frames, depth_clip):
        render, mask = _warp_source_frame(
            source_frame=frame,
            depth_map=depth,
            source_intrinsics=source_intrinsics,
            target_intrinsics=target_intrinsics,
            target_from_source=target_from_source,
        )
        renders.append(render)
        masks.append(mask)
    return torch.stack(renders, dim=0), torch.stack(masks, dim=0)
