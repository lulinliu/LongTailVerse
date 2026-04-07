from __future__ import annotations

from typing import Mapping


CANONICAL_CAMERA_ALIASES: Mapping[str, str] = {
    "front": "front",
    "camera_front_wide_120fov": "front",
    "camera_front_wide_120fov_undistorted": "front",
    "cross_left": "cross_left",
    "camera_cross_left_120fov": "cross_left",
    "camera_cross_left_120fov_undistorted": "cross_left",
    "cross_right": "cross_right",
    "camera_cross_right_120fov": "cross_right",
    "camera_cross_right_120fov_undistorted": "cross_right",
}

STAGE1_SOURCE_CAMERA = "front"
STAGE1_TARGET_IDS = {"cross_left": 0, "cross_right": 1}


def canonical_camera_name(camera_name: str) -> str:
    try:
        return CANONICAL_CAMERA_ALIASES[camera_name]
    except KeyError as exc:
        raise ValueError(f"unsupported camera name: {camera_name}") from exc


def camera_name_to_id(camera_name: str) -> int:
    canonical_name = canonical_camera_name(camera_name)
    try:
        return STAGE1_TARGET_IDS[canonical_name]
    except KeyError as exc:
        raise ValueError(f"camera is not a stage-1 target: {camera_name}") from exc


def is_stage1_source_camera(camera_name: str) -> bool:
    try:
        return canonical_camera_name(camera_name) == STAGE1_SOURCE_CAMERA
    except ValueError:
        return False


def is_stage1_target_camera(camera_name: str) -> bool:
    try:
        return canonical_camera_name(camera_name) in STAGE1_TARGET_IDS
    except ValueError:
        return False
