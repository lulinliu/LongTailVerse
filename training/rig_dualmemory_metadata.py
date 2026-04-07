from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from training.rig_parquet import CameraPaths, Stage1RigMetadata, build_stage1_metadata


TARGET_NAME_MAP = {
    "front_left": "cross_left",
    "front_right": "cross_right",
}
TARGET_IDS = {"front_left": 0, "front_right": 1}


@dataclass(frozen=True)
class FrontwideDualMemoryMetadata:
    uuid: str
    uuid_dir: Path
    source: CameraPaths
    targets: dict[str, CameraPaths]


def _rename_camera_paths(camera: CameraPaths, camera_key: str) -> CameraPaths:
    return CameraPaths(
        camera_key=camera_key,
        camera_name=camera.camera_name,
        video_path=camera.video_path,
        timestamps_path=camera.timestamps_path,
        intrinsics_path=camera.intrinsics_path,
        extrinsics_path=camera.extrinsics_path,
    )


def build_frontwide_dualmemory_metadata(uuid_dir: Path) -> FrontwideDualMemoryMetadata:
    base: Stage1RigMetadata = build_stage1_metadata(uuid_dir)
    targets = {
        semantic_key: _rename_camera_paths(base.targets[stage1_key], semantic_key)
        for semantic_key, stage1_key in TARGET_NAME_MAP.items()
    }
    return FrontwideDualMemoryMetadata(
        uuid=base.uuid,
        uuid_dir=base.uuid_dir,
        source=_rename_camera_paths(base.source, "front_wide"),
        targets=targets,
    )
