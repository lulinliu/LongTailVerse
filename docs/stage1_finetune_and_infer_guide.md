# Stage 1 Finetune And Infer Guide

## Goal

This note records:

- how the stage-1 finetune stack was implemented for the 6-camera rig setting
- what data layout it expects
- what finetune parameters and commands were validated
- how resume and multi-node training are configured
- how the original monocular TrajectoryCrafter inference path was stabilized without changing its input/output contract

## Training Task Definition

Current stage-1 scope:

- source camera: `front`
- target cameras: `cross_left`, `cross_right`
- geometry prior: lidar-projected front-view depth
- generation target: synchronized target-view video
- trainable modules: conditioning-heavy TrajectoryCrafter modules only

The training problem is:

`front clip + lidar depth + front->target warp prior + target-camera condition -> target camera clip`

This keeps the original CogVideoX prior mostly frozen and only adapts the conditioning path first.

For B0 mixed-prior training, the task extends to:

`front clip + {lidar or DepthCrafter} geometry prior + front->target warp prior + target-camera condition -> target camera clip`

## Data Layout

The validated training data root is:

- `/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid`

The main allowlist used for training is:

- `/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/qwen_frontwide_filter_simplecalib/merged/kept_uuids.json`

Each `uuid` directory is expected to contain:

- rectified videos and timestamps under `all_views_undistorted_simplecalib/camera/...`
- rectified pinhole calibration under `all_views_undistorted_simplecalib/calibration/...`
- lidar spins under `lidar/lidar_top_360fov/...`
- raw fallback calibration under `calibration/...` for older smoke-style samples if the undistorted calibration table is incomplete

The current metadata loader prefers:

1. `all_views_undistorted_simplecalib`
2. `all_views_undistorted_smoke`
3. `front_view_undistorted`
4. raw `camera/` and `calibration/` fallback only when needed

## Stage-1 Implementation

Main files:

- `training/camera_ids.py`
- `training/rig_parquet.py`
- `training/geometry_rig.py`
- `training/dataset_rig_stage1.py`
- `training/collate.py`
- `training/freeze.py`
- `training/forward_stage1.py`
- `training/train_stage1.py`
- `training/validate_stage1.py`
- `training/depthcrafter_cache.py`
- `training/lidar_depth_cache.py`
- `training/build_depthcrafter_cache.py`
- `training/build_lidar_depth_cache.py`

Key implementation details:

- `training/rig_parquet.py` resolves source/target video, timestamps, intrinsics, and extrinsics paths per `uuid`
- `training/geometry_rig.py` decodes Draco lidar, projects lidar into the front camera, and builds front-to-target warp priors
- `training/dataset_rig_stage1.py` builds one training sample with:
  - `source_frames`
  - `target_frames`
  - `source_depth`
  - `warp_render`
  - `warp_mask`
  - `prior_source`
  - `target_camera_id`
- `training/freeze.py` keeps only the conditioning-related transformer modules trainable
- `training/train_stage1.py` provides:
  - single-GPU training
  - `torchrun` DDP launch
  - checkpoint save
  - checkpoint resume

For B0 specifically:

- `DepthCrafter` priors are prepared offline with `training/build_depthcrafter_cache.py`
- `GT lidar -> front` priors are prepared offline with `training/build_lidar_depth_cache.py`
- cache loading is strict:
  - no required cache root means error
  - missing cache file means error
  - mismatched source indices means error
- both prior sources are stored as full-sequence front-depth caches at `geometry_size`
- training can pick an arbitrary valid `start_index` and slice the aligned depth sequence online
- geometry generation is explicitly decoupled from diffusion training resolution:
  - `geometry_size` for `DepthCrafter + warp`
  - `output_size` for generator training

## Finetune Parameters

Validated stage-1 baseline:

- `clip_length = 8`
- `sample_size = 384 x 672`
- `batch_size = 2` per GPU
- `learning_rate = 1e-4`
- `save_every = 1000`
- `preview_every = 200`
- `max_items = 18808`

Validated B0 smoke configuration:

- `clip_length = 8`
- `geometry_size = 576 x 1024`
- `output_size = 384 x 672`
- `batch_size = 1`
- `num_steps = 1`
- `prior_mode = mixed`
- `depthcrafter_prior_prob = 0.5`

Important note:

- `batch_size` in the trainer is per GPU, not global batch size
- `64 GPUs` with `--batch-size 2` means global batch size `128`

## Resume Support

`training/train_stage1.py` now supports:

- `--resume-from /path/to/stage1_step_xxxxxx.pt`

Resume restores:

- transformer weights
- optimizer state
- training step

## Validated Train Commands

### Single-GPU Smoke

```bash
module load Anaconda3/2025.06-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter
cd /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter

torchrun --standalone --nnodes=1 --nproc_per_node=1 -m training.train_stage1 \
  --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid \
  --uuid-allowlist-json /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/qwen_frontwide_filter_simplecalib/merged/kept_uuids.json \
  --device cuda \
  --clip-length 8 \
  --height 384 \
  --width 672 \
  --batch-size 2 \
  --num-workers 0 \
  --num-steps 1 \
  --save-every 1 \
  --preview-every 1 \
  --max-items 1 \
  --output-dir /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_ddp_smoke
```

### 2-GPU DDP Smoke

```bash
module load Anaconda3/2025.06-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter
cd /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter

torchrun --standalone --nnodes=1 --nproc_per_node=2 -m training.train_stage1 \
  --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid \
  --uuid-allowlist-json /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/qwen_frontwide_filter_simplecalib/merged/kept_uuids.json \
  --device cuda \
  --clip-length 8 \
  --height 384 \
  --width 672 \
  --batch-size 1 \
  --num-workers 0 \
  --num-steps 1 \
  --save-every 1 \
  --preview-every 1 \
  --max-items 2 \
  --output-dir /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_ddp2_smoke
```

### 64-GPU Finetune

Slurm script:

- `/scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_stage1_simplecalib_train_long_16nodes_4gpu.sbatch`

Submit:

```bash
sbatch /scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_stage1_simplecalib_train_long_16nodes_4gpu.sbatch
```

Resume from checkpoint:

```bash
RESUME_FROM=/path/to/stage1_step_001000.pt \
sbatch /scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_stage1_simplecalib_train_long_16nodes_4gpu.sbatch
```

## B0 Mixed-Prior Commands

### Build DepthCrafter Cache

```bash
module load Anaconda3/2025.06-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter
cd /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter

python -m training.build_depthcrafter_cache \
  --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid \
  --cache-root /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/depthcrafter_cache_b0 \
  --uuid-allowlist-json /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/qwen_frontwide_filter_simplecalib/merged/kept_uuids.json \
  --device cuda:0 \
  --cpu-offload model \
  --height 576 \
  --width 1024 \
  --depth-inference-steps 5 \
  --depth-guidance-scale 1.0
```

### Build Lidar Front-Depth Cache

```bash
module load Anaconda3/2025.06-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter
cd /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter

python -m training.build_lidar_depth_cache \
  --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid \
  --cache-root /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/lidar_front_depth_cache_b0 \
  --uuid-allowlist-json /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/qwen_frontwide_filter_simplecalib/merged/kept_uuids.json \
  --height 576 \
  --width 1024
```

### Train B0 With Mixed Priors

```bash
module load Anaconda3/2025.06-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter
cd /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter

python -m training.train_stage1 \
  --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid \
  --output-dir /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_b0 \
  --uuid-allowlist-json /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/qwen_frontwide_filter_simplecalib/merged/kept_uuids.json \
  --device cuda \
  --clip-length 8 \
  --height 384 \
  --width 672 \
  --geometry-height 576 \
  --geometry-width 1024 \
  --batch-size 2 \
  --num-workers 4 \
  --num-steps 20000 \
  --learning-rate 1e-4 \
  --save-every 1000 \
  --preview-every 200 \
  --prior-mode mixed \
  --lidar-cache-root /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/lidar_front_depth_cache_b0 \
  --depthcrafter-cache-root /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/depthcrafter_cache_b0 \
  --depthcrafter-prior-prob 0.3 \
  --max-items 18808
```

### Validated Full-Sequence Smoke

Validated result:

- `DepthCrafter` full-seq cache job `68801` completed successfully in `00:03:23`
- lidar full-seq cache job `68802` completed successfully in `00:01:20`
- 1-step mixed train job `68803` completed successfully in `00:02:07`
- cache artifacts:
  - `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_b0_fullseq_smoke/depthcrafter_cache/fullseq_h_576_w_1024/0012c147-11d8-4ec5-ac16-f3bbcb9ffb28/front_depth.pt`
  - `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_b0_fullseq_smoke/lidar_cache/fullseq_h_576_w_1024/0012c147-11d8-4ec5-ac16-f3bbcb9ffb28/front_depth.pt`
- training artifacts:
  - `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_b0_fullseq_smoke/train/checkpoints/stage1_step_000001.pt`
  - `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_b0_fullseq_smoke/train/previews/stage1_preview_step_000001.mp4`
  - `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_b0_fullseq_smoke/train/train_log.jsonl`
- smoke loss:
  - `0.16609516739845276`

Important implementation note:

- trying to run `DepthCrafter` directly at `384 x 672` failed with a U-Net size mismatch
- the validated fix was to keep `DepthCrafter + warp` at `576 x 1024` and then resize the resulting prior tensors to `384 x 672` for training

### Formal B0 Jobs

DepthCrafter cache precompute script:

- `/scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_depthcrafter_cache_long_1x1.sbatch`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_lidar_cache_long_1x1.sbatch`

Submit:

```bash
sbatch /scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_depthcrafter_cache_long_1x1.sbatch
sbatch /scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_lidar_cache_long_1x1.sbatch
```

Optional overrides:

```bash
CACHE_ROOT=/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/depthcrafter_cache_b0 \
MAX_ITEMS=18808 \
OVERWRITE=0 \
sbatch /scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_depthcrafter_cache_long_1x1.sbatch
```

```bash
CACHE_ROOT=/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/lidar_front_depth_cache_b0 \
MAX_ITEMS=18808 \
OVERWRITE=0 \
sbatch /scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_lidar_cache_long_1x1.sbatch
```

Parallel cache option:

- the cleaned `kept_uuids.json` now has `18808` uuids
- it has been split into 4 disjoint shards of `4702` uuids each:
  - `/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/qwen_frontwide_filter_simplecalib/merged/kept_uuids.shard_00_of_04.json`
  - `/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/qwen_frontwide_filter_simplecalib/merged/kept_uuids.shard_01_of_04.json`
  - `/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/qwen_frontwide_filter_simplecalib/merged/kept_uuids.shard_02_of_04.json`
  - `/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/qwen_frontwide_filter_simplecalib/merged/kept_uuids.shard_03_of_04.json`

Direct submit scripts for the 4 cache shards:

- `/scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_depthcrafter_cache_long_1x1_shard0.sbatch`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_depthcrafter_cache_long_1x1_shard1.sbatch`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_depthcrafter_cache_long_1x1_shard2.sbatch`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_depthcrafter_cache_long_1x1_shard3.sbatch`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_lidar_cache_long_1x1_shard0.sbatch`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_lidar_cache_long_1x1_shard1.sbatch`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_lidar_cache_long_1x1_shard2.sbatch`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_lidar_cache_long_1x1_shard3.sbatch`

Submit all 4:

```bash
sbatch /scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_depthcrafter_cache_long_1x1_shard0.sbatch
sbatch /scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_depthcrafter_cache_long_1x1_shard1.sbatch
sbatch /scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_depthcrafter_cache_long_1x1_shard2.sbatch
sbatch /scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_depthcrafter_cache_long_1x1_shard3.sbatch
sbatch /scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_lidar_cache_long_1x1_shard0.sbatch
sbatch /scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_lidar_cache_long_1x1_shard1.sbatch
sbatch /scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_lidar_cache_long_1x1_shard2.sbatch
sbatch /scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_lidar_cache_long_1x1_shard3.sbatch
```

64-GPU mixed training script:

- `/scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_mixed_train_long_16nodes_4gpu.sbatch`

Submit:

```bash
sbatch /scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_mixed_train_long_16nodes_4gpu.sbatch
```

Resume and override example:

```bash
LIDAR_CACHE_ROOT=/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/lidar_front_depth_cache_b0 \
DEPTHCRAFTER_CACHE_ROOT=/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/depthcrafter_cache_b0 \
DEPTHCRAFTER_PRIOR_PROB=0.3 \
RESUME_FROM=/path/to/stage1_step_001000.pt \
sbatch /scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_mixed_train_long_16nodes_4gpu.sbatch
```

## Batch-Size Sweep

Validated single-GPU sweep on H200:

- `bs=2`: success
- `bs=4`: CUDA OOM
- `bs=8`: CUDA OOM
- `bs=16`: CUDA OOM

Current recommendation:

- use `--batch-size 2` per GPU for this stage-1 stack at `clip_length=8` and `384x672`

## Inference Stabilization

Goal:

- keep the original monocular `TrajectoryCrafter` inference structure unchanged
- input remains a single video
- output remains the same output folder layout with generated novel-view videos

Files updated:

- `inference.py`
- `demo.py`

What was changed:

- moved `TrajCrafter` import to runtime so `python inference.py --help` no longer hangs on heavy imports
- added CLI validation for `traj` vs `target` camera modes
- resolved default checkpoint paths relative to repo root
- made `--low_gpu_memory_mode` parse robustly
- allowed prompt override to actually bypass caption generation
- removed several hard-coded shape assumptions in visualization paths
- added safer cleanup for depth/caption models

Inference smoke and final validated command:

### Target-Camera Smoke

Validated on 1 node / 1 GPU with Slurm job `68577`:

```bash
module load Anaconda3/2025.06-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter
cd /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter

python inference.py \
  --video_path test/videos/p7.mp4 \
  --out_dir experiments_smoke \
  --device cuda:0 \
  --mode gradual \
  --camera target \
  --target_pose 0 -15 0.2 0 0 \
  --video_length 8 \
  --stride 4 \
  --diffusion_inference_steps 2 \
  --depth_inference_steps 2 \
  --prompt "a driving scene"
```

Observed result:

- command exited `0`
- outputs written under `experiments_smoke/20260406_0140_p7/`
- generated files:
  - `input.mp4`
  - `render.mp4`
  - `mask.mp4`
  - `gen.mp4`
  - `viz.mp4`

Artifacts:

- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/experiments_smoke/20260406_0140_p7/input.mp4`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/experiments_smoke/20260406_0140_p7/render.mp4`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/experiments_smoke/20260406_0140_p7/mask.mp4`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/experiments_smoke/20260406_0140_p7/gen.mp4`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/experiments_smoke/20260406_0140_p7/viz.mp4`

### Trajectory-TXT Smoke

Validated on 1 node / 1 GPU with Slurm job `68578`:

```bash
module load Anaconda3/2025.06-1
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter
cd /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter

python inference.py \
  --video_path test/videos/p7.mp4 \
  --out_dir experiments_smoke \
  --device cuda:0 \
  --mode gradual \
  --camera traj \
  --traj_txt test/trajs/loop1.txt \
  --video_length 8 \
  --stride 4 \
  --diffusion_inference_steps 2 \
  --depth_inference_steps 2 \
  --prompt "a driving scene" \
  --exp_name 20260406_0140_p7_traj_smoke
```

Observed result:

- command exited `0`
- outputs written under `experiments_smoke/20260406_0140_p7_traj_smoke/`
- generated files:
  - `input.mp4`
  - `render.mp4`
  - `mask.mp4`
  - `gen.mp4`
  - `viz.mp4`

Artifacts:

- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/experiments_smoke/20260406_0140_p7_traj_smoke/input.mp4`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/experiments_smoke/20260406_0140_p7_traj_smoke/render.mp4`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/experiments_smoke/20260406_0140_p7_traj_smoke/mask.mp4`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/experiments_smoke/20260406_0140_p7_traj_smoke/gen.mp4`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/experiments_smoke/20260406_0140_p7_traj_smoke/viz.mp4`
