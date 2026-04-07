# Rig Stage 1 Training Usage

## Scope

This stage-1 stack targets the first autonomous-driving setup we agreed on:

- source camera is fixed to `front`
- target camera is limited to `cross_left` or `cross_right`
- lidar provides the depth prior
- only conditioning-heavy transformer modules are trainable in stage 1

## Phases

### Phase 1: Conditioning-only adaptation

Goal:
- keep the original CogVideoX prior mostly frozen
- train `ref_patch_embed` and `perceiver_cross_attention`
- use lidar depth, front reference video, and warped target prior

What is implemented:
- `training/camera_ids.py`
- `training/rig_parquet.py`
- `training/geometry_rig.py`
- `training/dataset_rig_stage1.py`
- `training/collate.py`
- `training/freeze.py`
- `training/forward_stage1.py`
- `training/train_stage1.py`
- `training/validate_stage1.py`

### Phase 2: Wider target coverage

Planned next:
- open more rig cameras beyond `cross_left/right`
- add stronger target-camera conditioning
- revisit prompt-only camera conditioning if it becomes a bottleneck

### Phase 3: Larger-model finetune

Planned next:
- unfreeze more of the CogVideoX transformer
- move from conditioning-only finetune toward broader post-training
- consider multi-source conditioning

## Current Sample Contract

Each dataset item returns:

- `source_frames`
- `target_frames`
- `source_depth`
- `warp_render`
- `warp_mask`
- `target_camera_id`

All video tensors are `[T, C, H, W]` in `[0, 1]`.

## Smoke Forward

Run one batch through the stage-1 loss:

```bash
module load Anaconda3/2025.06-1
conda activate /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter
cd /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter

python training/forward_stage1.py \
  --device cuda \
  --clip-length 8 \
  --height 384 \
  --width 672
```

This script:

- builds one stage-1 dataset sample
- loads tokenizer/text encoder/VAE/transformer/scheduler
- applies the stage-1 freeze policy
- runs one forward pass and prints a scalar loss

## Minimal Train Run

```bash
module load Anaconda3/2025.06-1
conda activate /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter
cd /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter

python training/train_stage1.py \
  --device cuda \
  --clip-length 8 \
  --height 384 \
  --width 672 \
  --batch-size 1 \
  --num-steps 10 \
  --save-every 5 \
  --preview-every 5 \
  --max-items 8 \
  --output-dir /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs
```

Outputs:

- checkpoints in `stage1_runs/checkpoints/`
- preview videos in `stage1_runs/previews/`
- step logs in `stage1_runs/train_log.jsonl`

## Data FT Simplecalib Run

Validated data source:

- `--data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid`
- `--uuid-allowlist-json /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/qwen_frontwide_filter_simplecalib/merged/kept_uuids.json`

The current metadata loader prefers:

- videos and timestamps from `all_views_undistorted_simplecalib/`
- intrinsics and extrinsics from `all_views_undistorted_simplecalib/calibration/` when the needed camera rows exist
- raw calibration fallback only for older smoke-style uuids with incomplete undistorted calibration tables

## Torchrun Smoke

Verified single-node `torchrun` command:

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

Observed GPU result:

- `loss = 0.15553702414035797`
- `max_memory_allocated_gb = 74.91276836395264`

Artifacts:

- `stage1_runs_ddp_smoke/checkpoints/stage1_step_000001.pt`
- `stage1_runs_ddp_smoke/previews/stage1_preview_step_000001.mp4`
- `stage1_runs_ddp_smoke/train_log.jsonl`

Verified true DDP code path on one node / two GPUs:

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

Observed DDP result:

- `loss = 0.19608992338180542`
- `max_memory_allocated_gb = 75.0451111793518`

Artifacts:

- `stage1_runs_ddp2_smoke/checkpoints/stage1_step_000001.pt`
- `stage1_runs_ddp2_smoke/previews/stage1_preview_step_000001.mp4`
- `stage1_runs_ddp2_smoke/train_log.jsonl`

## Batch-Size Sweep

Single-node, single-GPU Slurm scripts:

- `jobs/submit_trajcrafter_stage1_simplecalib_bs2_short_1x1.sbatch`
- `jobs/submit_trajcrafter_stage1_simplecalib_bs4_short_1x1.sbatch`
- `jobs/submit_trajcrafter_stage1_simplecalib_bs8_short_1x1.sbatch`
- `jobs/submit_trajcrafter_stage1_simplecalib_bs16_short_1x1.sbatch`

Validated sweep results on H200:

- `bs=2`: completed, `max_memory_allocated_gb = 129.81517505645752`
- `bs=4`: failed with CUDA OOM
- `bs=8`: failed with CUDA OOM
- `bs=16`: failed with CUDA OOM

Current recommendation:

- use `--batch-size 2` for this stage-1 stack at `clip_length=8` and `384x672`
- if you want a larger effective batch, add gradient accumulation in a follow-up change instead of increasing per-GPU batch size directly

## Notes

- `geometry_rig.py` uses `DracoPy` to decode lidar spins directly from `draco_encoded_pointcloud`.
- The current warp uses a simple pinhole approximation. For `data_ft/by_uuid`, this now lines up with the rectified simplecalib data layout because the undistorted views are already pinhole-style.
- Validation previews are debugging videos that show `source | warp | target | mask`, not full diffusion rollouts yet.
