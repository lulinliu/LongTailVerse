from pathlib import Path


REPO_ROOT = Path("/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter")
JOBS_ROOT = REPO_ROOT.parent / "jobs"


def test_b0_cache_job_script_exists_and_uses_geometry_resolution():
    script_path = JOBS_ROOT / "submit_trajcrafter_b0_depthcrafter_cache_long_1x1.sbatch"

    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")
    assert "--height 576" in content
    assert "--width 1024" in content
    assert "--cache-root" in content
    assert "--clip-length" not in content


def test_b0_lidar_cache_job_script_exists_and_uses_geometry_resolution():
    script_path = JOBS_ROOT / "submit_trajcrafter_b0_lidar_cache_long_1x1.sbatch"

    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")
    assert "build_lidar_depth_cache" in content
    assert "--height 576" in content
    assert "--width 1024" in content
    assert "--cache-root" in content


def test_b0_mixed_train_job_script_exists_and_uses_mixed_prior_flags():
    script_path = JOBS_ROOT / "submit_trajcrafter_b0_mixed_train_long_16nodes_4gpu.sbatch"

    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")
    assert "--prior-mode mixed" in content
    assert "--geometry-height 576" in content
    assert "--geometry-width 1024" in content
    assert "--lidar-cache-root" in content
    assert "--depthcrafter-cache-root" in content
