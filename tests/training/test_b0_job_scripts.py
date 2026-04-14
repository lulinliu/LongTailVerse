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


def test_rgb_only_depthcrafter_smoke_job_script_exists_and_uses_two_gpus():
    script_path = JOBS_ROOT / "submit_trajcrafter_rgb_only_depthcrafter_cache_smoke_short_1node_2gpu.sbatch"

    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")
    assert "#SBATCH --partition=short" in content
    assert "#SBATCH --ntasks=2" in content
    assert "#SBATCH --gres=gpu:2" in content
    assert "--height 384" in content
    assert "--width 672" in content
    assert "--num-shards \"$SLURM_NTASKS\"" in content


def test_rgb_only_depthcrafter_long_job_script_exists_and_uses_sixteen_gpus_multi_node():
    script_path = JOBS_ROOT / "submit_trajcrafter_rgb_only_depthcrafter_cache_long_4nodes_16gpu.sbatch"

    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")
    assert "#SBATCH --partition=long" in content
    assert "#SBATCH --nodes=4" in content
    assert "#SBATCH --ntasks=16" in content
    assert "#SBATCH --ntasks-per-node=4" in content
    assert "#SBATCH --gres=gpu:4" in content
    assert "--height 384" in content
    assert "--width 672" in content
    assert "--num-shards \"$SLURM_NTASKS\"" in content


def test_rgb_only_depthcrafter_smoke_train_job_script_exists_and_uses_ddp_depthcrafter_mode():
    script_path = JOBS_ROOT / "submit_trajcrafter_rgb_only_depthcrafter_smoke_short_1node_2gpu.sbatch"

    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")
    assert "#SBATCH --partition=short" in content
    assert "#SBATCH --gres=gpu:2" in content
    assert "build_depthcrafter_cache" in content
    assert "torchrun" in content
    assert "--nproc_per_node=2" in content
    assert "--prior-mode depthcrafter" in content
    assert "--depthcrafter-cache-root" in content
    assert "--geometry-height" not in content
    assert "--geometry-width" not in content


def test_rgb_only_depthcrafter_train_job_script_exists_and_uses_sixteen_gpu_depthcrafter_mode():
    script_path = JOBS_ROOT / "submit_trajcrafter_rgb_only_depthcrafter_train_long_4nodes_16gpu.sbatch"

    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")
    assert "#SBATCH --partition=long" in content
    assert "#SBATCH --nodes=4" in content
    assert "#SBATCH --ntasks=4" in content
    assert "#SBATCH --ntasks-per-node=1" in content
    assert "#SBATCH --gres=gpu:4" in content
    assert 'NPROC_PER_NODE="${NPROC_PER_NODE:-4}"' in content
    assert '--nproc_per_node="\'"$NPROC_PER_NODE"\'"' in content
    assert "--prior-mode depthcrafter" in content
    assert "--depthcrafter-cache-root" in content
    assert "--lidar-cache-root" not in content
    assert "--geometry-height" not in content
    assert "--geometry-width" not in content
