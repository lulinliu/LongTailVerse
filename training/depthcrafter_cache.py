from __future__ import annotations

import hashlib
from pathlib import Path

import torch


def _central_depthcrafter_cache_file(
    cache_root: Path,
    uuid: str,
    output_size: tuple[int, int],
) -> Path:
    height, width = output_size
    return cache_root / f"fullseq_h_{height}_w_{width}" / uuid / "front_depth.pt"


def _uuid_scoped_depthcrafter_cache_file(
    cache_root: Path,
    uuid: str,
    output_size: tuple[int, int],
) -> Path:
    height, width = output_size
    return cache_root / uuid / "depthcrafter_cache" / f"fullseq_h_{height}_w_{width}" / "front_depth.pt"


def depthcrafter_cache_file(
    cache_root: Path,
    uuid: str,
    output_size: tuple[int, int],
) -> Path:
    if (cache_root / uuid).is_dir():
        return _uuid_scoped_depthcrafter_cache_file(cache_root=cache_root, uuid=uuid, output_size=output_size)
    return _central_depthcrafter_cache_file(cache_root=cache_root, uuid=uuid, output_size=output_size)


def save_depthcrafter_depth_sequence(
    cache_root: Path,
    uuid: str,
    output_size: tuple[int, int],
    source_indices: list[int],
    depth_sequence: torch.Tensor,
) -> Path:
    expected_shape = (len(source_indices), 1, output_size[0], output_size[1])
    if tuple(depth_sequence.shape) != expected_shape:
        raise ValueError(
            f"depth_sequence shape mismatch for {uuid}: expected {expected_shape}, got {tuple(depth_sequence.shape)}"
        )

    cache_path = depthcrafter_cache_file(
        cache_root=cache_root,
        uuid=uuid,
        output_size=output_size,
    )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "uuid": uuid,
            "output_size": tuple(output_size),
            "source_indices": list(source_indices),
            "depth_sequence": depth_sequence.detach().cpu().half(),
        },
        cache_path,
    )
    return cache_path


def _load_depthcrafter_payload(
    cache_root: Path | None,
    uuid: str,
    output_size: tuple[int, int],
) -> dict:
    if cache_root is None:
        raise ValueError("depthcrafter_cache_root is required when prior_mode uses depthcrafter")

    cache_candidates = [
        depthcrafter_cache_file(cache_root=cache_root, uuid=uuid, output_size=output_size),
        _uuid_scoped_depthcrafter_cache_file(cache_root=cache_root, uuid=uuid, output_size=output_size),
        _central_depthcrafter_cache_file(cache_root=cache_root, uuid=uuid, output_size=output_size),
    ]
    cache_path = next((candidate for candidate in cache_candidates if candidate.exists()), None)
    if cache_path is None:
        raise FileNotFoundError(f"missing DepthCrafter cache for {uuid}: tried {cache_candidates}")
    return torch.load(cache_path, map_location="cpu", weights_only=True)


def load_depthcrafter_depth_sequence(
    cache_root: Path | None,
    uuid: str,
    output_size: tuple[int, int],
) -> torch.Tensor:
    payload = _load_depthcrafter_payload(cache_root=cache_root, uuid=uuid, output_size=output_size)
    depth_sequence = payload["depth_sequence"].float()
    expected_shape = (len(payload["source_indices"]), 1, output_size[0], output_size[1])
    if tuple(depth_sequence.shape) != expected_shape:
        raise ValueError(
            f"cached depth shape mismatch for {uuid}: expected {expected_shape}, got {tuple(depth_sequence.shape)}"
        )
    return depth_sequence


def load_depthcrafter_depth_slice(
    cache_root: Path | None,
    uuid: str,
    output_size: tuple[int, int],
    start_index: int,
    clip_length: int,
    source_indices: list[int],
) -> torch.Tensor:
    payload = _load_depthcrafter_payload(cache_root=cache_root, uuid=uuid, output_size=output_size)
    cached_indices = list(payload["source_indices"])
    expected_indices = cached_indices[start_index : start_index + clip_length]
    if len(expected_indices) != clip_length:
        raise ValueError(
            f"requested slice exceeds cached DepthCrafter sequence for {uuid}: "
            f"start_index={start_index}, clip_length={clip_length}, total={len(cached_indices)}"
        )
    if expected_indices != list(source_indices):
        raise ValueError(
            f"cached source_indices mismatch for {uuid}: expected {list(source_indices)}, got {expected_indices}"
        )

    depth_sequence = payload["depth_sequence"].float()
    expected_shape = (len(cached_indices), 1, output_size[0], output_size[1])
    if tuple(depth_sequence.shape) != expected_shape:
        raise ValueError(
            f"cached depth shape mismatch for {uuid}: expected {expected_shape}, got {tuple(depth_sequence.shape)}"
        )
    return depth_sequence[start_index : start_index + clip_length]


def choose_depthcrafter_prior(
    uuid: str,
    target_camera: str,
    source_indices: list[int],
    probability: float,
) -> bool:
    if probability <= 0.0:
        return False
    if probability >= 1.0:
        return True

    key = f"{uuid}:{target_camera}:{','.join(str(index) for index in source_indices)}"
    digest = hashlib.sha1(key.encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:8], byteorder="big", signed=False) / float(2**64 - 1)
    return bucket < probability
