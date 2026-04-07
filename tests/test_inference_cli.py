from __future__ import annotations

from argparse import Namespace
from pathlib import Path

import pytest

from inference import finalize_options


def _base_opts(tmp_path: Path) -> Namespace:
    video_path = tmp_path / "input.mp4"
    video_path.write_bytes(b"fake")
    return Namespace(
        video_path=str(video_path),
        out_dir=str(tmp_path / "outputs"),
        device="cpu",
        exp_name=None,
        seed=43,
        video_length=49,
        fps=10,
        stride=1,
        server_name=None,
        radius_scale=1.0,
        camera="traj",
        mode="gradual",
        mask=False,
        traj_txt="test/trajs/loop1.txt",
        target_pose=None,
        near=0.0001,
        far=10000.0,
        anchor_idx=0,
        low_gpu_memory_mode=False,
        model_name="checkpoints/CogVideoX-Fun-V1.1-5b-InP",
        sampler_name="DDIM_Origin",
        transformer_path="checkpoints/TrajectoryCrafter",
        sample_size=[384, 672],
        diffusion_guidance_scale=6.0,
        diffusion_inference_steps=50,
        prompt=None,
        negative_prompt="neg",
        refine_prompt=" refine",
        blip_path="checkpoints/blip2-opt-2.7b",
        unet_path="checkpoints/DepthCrafter",
        pre_train_path="checkpoints/stable-video-diffusion-img2vid",
        cpu_offload="model",
        depth_inference_steps=5,
        depth_guidance_scale=1.0,
        window_size=110,
        overlap=25,
        max_res=1024,
    )


def test_finalize_options_sets_exp_name_save_dir_and_repo_relative_paths(tmp_path: Path):
    opts = _base_opts(tmp_path)
    repo_root = Path("/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter")

    finalized = finalize_options(opts, repo_root=repo_root)

    assert finalized.exp_name.endswith("input")
    assert Path(finalized.save_dir).is_dir()
    assert Path(finalized.model_name) == repo_root / "checkpoints/CogVideoX-Fun-V1.1-5b-InP"
    assert Path(finalized.transformer_path) == repo_root / "checkpoints/TrajectoryCrafter"


def test_finalize_options_requires_traj_txt_for_traj_camera(tmp_path: Path):
    opts = _base_opts(tmp_path)
    opts.traj_txt = None

    with pytest.raises(ValueError, match="traj_txt"):
        finalize_options(opts)


def test_finalize_options_requires_target_pose_for_target_camera(tmp_path: Path):
    opts = _base_opts(tmp_path)
    opts.camera = "target"
    opts.target_pose = None

    with pytest.raises(ValueError, match="target_pose"):
        finalize_options(opts)


def test_finalize_options_keeps_explicit_prompt_and_target_pose(tmp_path: Path):
    opts = _base_opts(tmp_path)
    opts.camera = "target"
    opts.target_pose = [0.0, -30.0, 0.3, 0.0, 0.0]
    opts.prompt = "a car driving"

    finalized = finalize_options(opts)

    assert finalized.prompt == "a car driving"
    assert finalized.target_pose == [0.0, -30.0, 0.3, 0.0, 0.0]
