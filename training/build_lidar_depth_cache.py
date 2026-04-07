from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ is None or __package__ == "":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.geometry_rig import aligned_lidar_indices_for_source, render_lidar_depth_clip, source_frame_count
from training.lidar_depth_cache import lidar_cache_file, save_lidar_depth_sequence
from training.rig_parquet import build_stage1_metadata, discover_uuid_dirs, filter_uuid_dirs, load_uuid_allowlist


def build_lidar_cache_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build full-sequence aligned front-view lidar depth caches for B0 training.")
    parser.add_argument("--data-root", type=Path, default=Path("/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid"))
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--uuid-allowlist-json", type=Path, default=Path("/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/qwen_frontwide_filter_simplecalib/merged/kept_uuids.json"))
    parser.add_argument("--height", type=int, default=576)
    parser.add_argument("--width", type=int, default=1024)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser


def build_cache_for_uuid(
    uuid_dir: Path,
    output_size: tuple[int, int],
    cache_root: Path,
    overwrite: bool,
) -> Path:
    metadata = build_stage1_metadata(uuid_dir)
    frame_count = source_frame_count(metadata)
    source_indices = list(range(frame_count))
    lidar_indices = aligned_lidar_indices_for_source(metadata, source_indices)
    cache_path = lidar_cache_file(
        cache_root=cache_root,
        uuid=metadata.uuid,
        output_size=output_size,
    )
    if cache_path.exists() and not overwrite:
        return cache_path

    depth_sequence = render_lidar_depth_clip(
        uuid_dir=metadata.uuid_dir,
        camera_name=metadata.source.camera_name,
        intrinsics_path=metadata.source.intrinsics_path,
        extrinsics_path=metadata.source.extrinsics_path,
        lidar_indices=lidar_indices,
        output_size=output_size,
    )
    return save_lidar_depth_sequence(
        cache_root=cache_root,
        uuid=metadata.uuid,
        output_size=output_size,
        source_indices=source_indices,
        lidar_indices=lidar_indices,
        depth_sequence=depth_sequence,
    )


def main() -> None:
    parser = build_lidar_cache_parser()
    args = parser.parse_args()

    uuid_dirs = discover_uuid_dirs(args.data_root)
    uuid_dirs = filter_uuid_dirs(uuid_dirs, load_uuid_allowlist(args.uuid_allowlist_json))
    if args.max_items is not None:
        uuid_dirs = uuid_dirs[: args.max_items]

    built = []
    output_size = (args.height, args.width)
    for uuid_dir in uuid_dirs:
        cache_path = build_cache_for_uuid(
            uuid_dir=uuid_dir,
            output_size=output_size,
            cache_root=args.cache_root,
            overwrite=args.overwrite,
        )
        built.append(str(cache_path))

    print({"count": len(built), "last_cache_path": built[-1] if built else None})


if __name__ == "__main__":
    main()
