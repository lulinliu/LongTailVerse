from pathlib import Path


REPO_ROOT = Path("/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter")
JOBS_ROOT = REPO_ROOT.parent / "jobs"


def test_frontwide_dualmemory_1node_smoke_script_exists_and_targets_new_trainer():
    script_path = JOBS_ROOT / "submit_frontwide_dualmemory_smoke_1node_2gpu.sbatch"

    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")
    assert "training.train_frontwide_dualmemory" in content
    assert "frontwide_dualmemory" in content
    assert "--nproc_per_node=2" in content
    assert "--data-root" in content
    assert "--synthetic-smoke" not in content


def test_frontwide_dualmemory_2node_smoke_script_exists_and_uses_two_nodes():
    script_path = JOBS_ROOT / "submit_frontwide_dualmemory_smoke_2node_2gpu.sbatch"

    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")
    assert "#SBATCH --nodes=2" in content
    assert "#SBATCH --gres=gpu:1" in content
    assert "training.train_frontwide_dualmemory" in content
    assert "--data-root" in content
    assert "--synthetic-smoke" not in content


def test_frontwide_dualmemory_8gpu_train_script_exists_and_uses_new_output_root():
    script_path = JOBS_ROOT / "submit_frontwide_dualmemory_train_8gpu.sbatch"

    assert script_path.exists()
    content = script_path.read_text(encoding="utf-8")
    assert "#SBATCH --gres=gpu:8" in content
    assert "stage1_runs_frontwide_dualmemory_8gpu" in content
    assert "training.train_frontwide_dualmemory" in content
    assert "--data-root" in content
    assert "--synthetic-smoke" not in content
