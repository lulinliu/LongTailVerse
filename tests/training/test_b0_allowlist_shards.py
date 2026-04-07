from pathlib import Path
import json


MERGED_ROOT = Path("/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/qwen_frontwide_filter_simplecalib/merged")
JOBS_ROOT = Path("/scratch/project/prj-02-phai-lab/lulin/longtail/jobs")


def test_b0_allowlist_is_split_into_four_disjoint_shards():
    base = json.loads((MERGED_ROOT / "kept_uuids.json").read_text())
    shards = []
    for shard_id in range(4):
        shard_path = MERGED_ROOT / f"kept_uuids.shard_{shard_id:02d}_of_04.json"
        assert shard_path.exists()
        shards.append(json.loads(shard_path.read_text()))

    flat = [uuid for shard in shards for uuid in shard]
    assert len(flat) == len(base)
    assert len(set(flat)) == len(base)
    assert set(flat) == set(base)


def test_b0_has_four_cache_submission_wrappers():
    for shard_id in range(4):
        depthcrafter_script = JOBS_ROOT / f"submit_trajcrafter_b0_depthcrafter_cache_long_1x1_shard{shard_id}.sbatch"
        lidar_script = JOBS_ROOT / f"submit_trajcrafter_b0_lidar_cache_long_1x1_shard{shard_id}.sbatch"
        assert depthcrafter_script.exists()
        assert lidar_script.exists()
