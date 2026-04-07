from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class CameraPaths:
    camera_key: str
    camera_name: str
    video_path: Path
    timestamps_path: Path
    intrinsics_path: Path
    extrinsics_path: Path


@dataclass(frozen=True)
class Stage1RigMetadata:
    uuid: str
    uuid_dir: Path
    source: CameraPaths
    targets: dict[str, CameraPaths]


def discover_uuid_dirs(data_root: Path) -> list[Path]:
    return sorted(path for path in data_root.iterdir() if path.is_dir())


def load_uuid_allowlist(path: Path | None) -> set[str] | None:
    if path is None:
        return None
    return set(json.loads(path.read_text()))


def filter_uuid_dirs(uuid_dirs: list[Path], allowlist: set[str] | None) -> list[Path]:
    if allowlist is None:
        return uuid_dirs
    return [uuid_dir for uuid_dir in uuid_dirs if uuid_dir.name in allowlist]


def _first_existing(*candidates: Path) -> Path:
    for candidate in candidates:
        if candidate.exists():
            return candidate
    return candidates[0]


@lru_cache(maxsize=64)
def _read_parquet_table(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


def _parquet_has_named_item(path: Path, uuid: str, name_field: str, item_name: str) -> bool:
    if not path.exists():
        return False

    table = _read_parquet_table(str(path))
    fallback_name = item_name.removesuffix("_undistorted")
    if isinstance(table.index, pd.MultiIndex):
        return (uuid, item_name) in table.index or (uuid, fallback_name) in table.index

    if "clip_id" not in table.columns:
        return False

    names_to_check = [item_name, fallback_name]
    if name_field in table.columns:
        for candidate in names_to_check:
            if ((table["clip_id"] == uuid) & (table[name_field] == candidate)).any():
                return True

    source_name_field = f"source_{name_field}"
    if source_name_field in table.columns:
        for candidate in names_to_check:
            if ((table["clip_id"] == uuid) & (table[source_name_field] == candidate)).any():
                return True

    return False


def _choose_calibration_path(*, uuid: str, item_name: str, name_field: str, candidates: tuple[Path, ...]) -> Path:
    for candidate in candidates:
        if _parquet_has_named_item(candidate, uuid, name_field, item_name):
            return candidate
    return candidates[-1]


def build_stage1_metadata(uuid_dir: Path) -> Stage1RigMetadata:
    uuid = uuid_dir.name

    undistorted_root = _first_existing(
        uuid_dir / "all_views_undistorted_simplecalib",
        uuid_dir / "all_views_undistorted_smoke",
        uuid_dir / "front_view_undistorted",
    )

    source = CameraPaths(
        camera_key="front",
        camera_name="camera_front_wide_120fov_undistorted",
        video_path=_first_existing(
            undistorted_root
            / "camera/camera_front_wide_120fov_undistorted"
            / f"{uuid}.camera_front_wide_120fov_undistorted.mp4",
            uuid_dir
            / "front_view_undistorted/camera/camera_front_wide_120fov_undistorted"
            / f"{uuid}.camera_front_wide_120fov_undistorted.mp4",
            uuid_dir
            / "all_views_undistorted_smoke/camera/camera_front_wide_120fov_undistorted"
            / f"{uuid}.camera_front_wide_120fov_undistorted.mp4",
            uuid_dir
            / "camera/camera_front_wide_120fov"
            / f"{uuid}.camera_front_wide_120fov.mp4",
        ),
        timestamps_path=_first_existing(
            undistorted_root
            / "camera/camera_front_wide_120fov_undistorted"
            / f"{uuid}.camera_front_wide_120fov_undistorted.timestamps.parquet",
            uuid_dir
            / "front_view_undistorted/camera/camera_front_wide_120fov_undistorted"
            / f"{uuid}.camera_front_wide_120fov_undistorted.timestamps.parquet",
            uuid_dir
            / "all_views_undistorted_smoke/camera/camera_front_wide_120fov_undistorted"
            / f"{uuid}.camera_front_wide_120fov_undistorted.timestamps.parquet",
            uuid_dir
            / "camera/camera_front_wide_120fov"
            / f"{uuid}.camera_front_wide_120fov.timestamps.parquet",
        ),
        intrinsics_path=_choose_calibration_path(
            uuid=uuid,
            item_name="camera_front_wide_120fov_undistorted",
            name_field="camera_name",
            candidates=(
                undistorted_root / "calibration/camera_intrinsics/camera_intrinsics.parquet",
                uuid_dir
                / "front_view_undistorted/calibration/camera_intrinsics/camera_intrinsics.parquet",
                uuid_dir
                / "all_views_undistorted_smoke/calibration/camera_intrinsics/camera_intrinsics.parquet",
                uuid_dir / "calibration/camera_intrinsics/camera_intrinsics.parquet",
            ),
        ),
        extrinsics_path=_choose_calibration_path(
            uuid=uuid,
            item_name="camera_front_wide_120fov_undistorted",
            name_field="sensor_name",
            candidates=(
                undistorted_root / "calibration/sensor_extrinsics/sensor_extrinsics.parquet",
                uuid_dir
                / "front_view_undistorted/calibration/sensor_extrinsics/sensor_extrinsics.parquet",
                uuid_dir
                / "all_views_undistorted_smoke/calibration/sensor_extrinsics/sensor_extrinsics.parquet",
                uuid_dir / "calibration/sensor_extrinsics/sensor_extrinsics.parquet",
            ),
        ),
    )

    targets = {}
    for camera_key in ("cross_left", "cross_right"):
        target_camera_name = f"camera_{camera_key}_120fov_undistorted"
        targets[camera_key] = CameraPaths(
            camera_key=camera_key,
            camera_name=target_camera_name,
            video_path=_first_existing(
                undistorted_root
                / f"camera/{target_camera_name}"
                / f"{uuid}.{target_camera_name}.mp4",
                uuid_dir
                / f"all_views_undistorted_smoke/camera/{target_camera_name}"
                / f"{uuid}.{target_camera_name}.mp4",
                uuid_dir
                / f"camera/camera_{camera_key}_120fov"
                / f"{uuid}.camera_{camera_key}_120fov.mp4",
            ),
            timestamps_path=_first_existing(
                undistorted_root
                / f"camera/{target_camera_name}"
                / f"{uuid}.{target_camera_name}.timestamps.parquet",
                uuid_dir
                / f"all_views_undistorted_smoke/camera/{target_camera_name}"
                / f"{uuid}.{target_camera_name}.timestamps.parquet",
                uuid_dir
                / f"camera/camera_{camera_key}_120fov"
                / f"{uuid}.camera_{camera_key}_120fov.timestamps.parquet",
            ),
            intrinsics_path=_choose_calibration_path(
                uuid=uuid,
                item_name=target_camera_name,
                name_field="camera_name",
                candidates=(
                    undistorted_root / "calibration/camera_intrinsics/camera_intrinsics.parquet",
                    uuid_dir
                    / "all_views_undistorted_smoke/calibration/camera_intrinsics/camera_intrinsics.parquet",
                    uuid_dir / "calibration/camera_intrinsics/camera_intrinsics.parquet",
                ),
            ),
            extrinsics_path=_choose_calibration_path(
                uuid=uuid,
                item_name=target_camera_name,
                name_field="sensor_name",
                candidates=(
                    undistorted_root / "calibration/sensor_extrinsics/sensor_extrinsics.parquet",
                    uuid_dir
                    / "all_views_undistorted_smoke/calibration/sensor_extrinsics/sensor_extrinsics.parquet",
                    uuid_dir / "calibration/sensor_extrinsics/sensor_extrinsics.parquet",
                ),
            ),
        )

    return Stage1RigMetadata(
        uuid=uuid,
        uuid_dir=uuid_dir,
        source=source,
        targets=targets,
    )
