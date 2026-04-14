from pathlib import Path

import pytest
import torch

from training.depthcrafter_cache import depthcrafter_cache_file, load_depthcrafter_depth_slice, save_depthcrafter_depth_sequence
from training.lidar_depth_cache import load_lidar_depth_slice, save_lidar_depth_sequence


def test_depthcrafter_full_sequence_cache_supports_arbitrary_start_index(tmp_path: Path):
    depth_sequence = torch.arange(5 * 1 * 4 * 6, dtype=torch.float32).reshape(5, 1, 4, 6)
    save_depthcrafter_depth_sequence(
        cache_root=tmp_path,
        uuid="demo-uuid",
        output_size=(4, 6),
        source_indices=[0, 1, 2, 3, 4],
        depth_sequence=depth_sequence,
    )

    depth_slice = load_depthcrafter_depth_slice(
        cache_root=tmp_path,
        uuid="demo-uuid",
        output_size=(4, 6),
        start_index=2,
        clip_length=2,
        source_indices=[2, 3],
    )

    assert torch.equal(depth_slice, depth_sequence[2:4])


def test_lidar_full_sequence_cache_supports_arbitrary_start_index(tmp_path: Path):
    depth_sequence = torch.full((6, 1, 4, 6), 3.0)
    save_lidar_depth_sequence(
        cache_root=tmp_path,
        uuid="demo-uuid",
        output_size=(4, 6),
        source_indices=[0, 1, 2, 3, 4, 5],
        lidar_indices=[10, 11, 12, 13, 14, 15],
        depth_sequence=depth_sequence,
    )

    depth_slice = load_lidar_depth_slice(
        cache_root=tmp_path,
        uuid="demo-uuid",
        output_size=(4, 6),
        start_index=1,
        clip_length=3,
        source_indices=[1, 2, 3],
    )

    assert torch.equal(depth_slice, depth_sequence[1:4])


def test_depthcrafter_full_sequence_cache_rejects_misaligned_source_indices(tmp_path: Path):
    depth_sequence = torch.zeros((4, 1, 4, 6), dtype=torch.float32)
    save_depthcrafter_depth_sequence(
        cache_root=tmp_path,
        uuid="demo-uuid",
        output_size=(4, 6),
        source_indices=[0, 1, 2, 3],
        depth_sequence=depth_sequence,
    )

    with pytest.raises(ValueError, match="source_indices mismatch"):
        load_depthcrafter_depth_slice(
            cache_root=tmp_path,
            uuid="demo-uuid",
            output_size=(4, 6),
            start_index=1,
            clip_length=2,
            source_indices=[0, 1],
        )


def test_depthcrafter_cache_can_be_saved_under_by_uuid_root(tmp_path: Path):
    by_uuid_root = tmp_path / "by_uuid"
    (by_uuid_root / "demo-uuid").mkdir(parents=True)
    depth_sequence = torch.arange(3 * 1 * 4 * 6, dtype=torch.float32).reshape(3, 1, 4, 6)

    cache_path = save_depthcrafter_depth_sequence(
        cache_root=by_uuid_root,
        uuid="demo-uuid",
        output_size=(4, 6),
        source_indices=[0, 1, 2],
        depth_sequence=depth_sequence,
    )

    expected_path = by_uuid_root / "demo-uuid" / "depthcrafter_cache" / "fullseq_h_4_w_6" / "front_depth.pt"
    assert cache_path == expected_path
    assert depthcrafter_cache_file(by_uuid_root, "demo-uuid", (4, 6)) == expected_path
    payload = torch.load(cache_path, map_location="cpu", weights_only=True)
    assert payload["depth_sequence"].dtype == torch.float16


def test_depthcrafter_slice_loader_reads_uuid_scoped_cache_layout(tmp_path: Path):
    by_uuid_root = tmp_path / "by_uuid"
    (by_uuid_root / "demo-uuid").mkdir(parents=True)
    depth_sequence = torch.arange(5 * 1 * 4 * 6, dtype=torch.float32).reshape(5, 1, 4, 6)
    save_depthcrafter_depth_sequence(
        cache_root=by_uuid_root,
        uuid="demo-uuid",
        output_size=(4, 6),
        source_indices=[0, 1, 2, 3, 4],
        depth_sequence=depth_sequence,
    )

    depth_slice = load_depthcrafter_depth_slice(
        cache_root=by_uuid_root,
        uuid="demo-uuid",
        output_size=(4, 6),
        start_index=1,
        clip_length=3,
        source_indices=[1, 2, 3],
    )

    assert torch.equal(depth_slice, depth_sequence[1:4])
