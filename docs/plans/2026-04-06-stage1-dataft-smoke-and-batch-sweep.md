# Stage 1 Data FT Smoke And Batch Sweep

## Scope

This note records the first cluster-side verification pass for the rig stage-1 trainer on:

- data root: `/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid`
- allowlist: `/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/qwen_frontwide_filter_simplecalib/merged/kept_uuids.json`
- camera inputs: rectified `all_views_undistorted_simplecalib`

## Code State Verified

Verified before cluster launch:

- `training/rig_parquet.py` prefers `all_views_undistorted_simplecalib` for video and calibration on `data_ft`
- legacy smoke uuids still fall back to raw calibration when undistorted calibration tables are incomplete
- `training/train_stage1.py` supports `torchrun` launch and allowlist filtering
- `tests/training` passed locally with:

```bash
cd /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter
/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/pytest tests/training -v
```

Observed result:

- `11 passed in 19.70s`

## Single-GPU Torchrun Smoke

Cluster command:

```bash
srun -p short --gres=gpu:1 --cpus-per-task=8 --mem=64G --time=00:30:00 bash -lc '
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
'
```

Slurm job:

- `68568`

Observed result:

- command exited `0`
- summary printed `{'steps': 1, 'trainable_count': 23, 'log_path': '/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_ddp_smoke/train_log.jsonl'}`
- log record: `loss = 0.15553702414035797`
- log record: `max_memory_allocated_gb = 74.91276836395264`

Artifacts:

- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_ddp_smoke/checkpoints/stage1_step_000001.pt`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_ddp_smoke/previews/stage1_preview_step_000001.mp4`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_ddp_smoke/train_log.jsonl`

## Two-GPU DDP Smoke

Cluster command:

```bash
srun -p short --gres=gpu:2 --cpus-per-task=8 --mem=96G --time=00:30:00 bash -lc '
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
'
```

Slurm job:

- `68574`

Observed result:

- command exited `0`
- this exercised the real `WORLD_SIZE=2` DDP path
- summary printed `{'steps': 1, 'trainable_count': 23, 'log_path': '/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_ddp2_smoke/train_log.jsonl'}`
- log record: `loss = 0.19608992338180542`
- log record: `max_memory_allocated_gb = 75.0451111793518`

Artifacts:

- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_ddp2_smoke/checkpoints/stage1_step_000001.pt`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_ddp2_smoke/previews/stage1_preview_step_000001.mp4`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_ddp2_smoke/train_log.jsonl`

## Batch-Size Sweep

Submitted scripts:

- `/scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_stage1_simplecalib_bs2_short_1x1.sbatch`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_stage1_simplecalib_bs4_short_1x1.sbatch`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_stage1_simplecalib_bs8_short_1x1.sbatch`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_stage1_simplecalib_bs16_short_1x1.sbatch`

Submitted Slurm jobs:

- `68569` for `bs=2`
- `68570` for `bs=4`
- `68571` for `bs=8`
- `68572` for `bs=16`

Accounting summary from `sacct`:

- `68569`: `COMPLETED`, elapsed `00:01:05`
- `68570`: `FAILED`, elapsed `00:00:51`
- `68571`: `FAILED`, elapsed `00:01:11`
- `68572`: `FAILED`, elapsed `00:01:29`

Observed results:

- `bs=2`: success, `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_batch_sweep/bs2_job_68569/train_log.jsonl` recorded `max_memory_allocated_gb = 129.81517505645752`
- `bs=4`: CUDA OOM, log reported `Tried to allocate 382.00 MiB` with only `229.69 MiB` free on a `139.81 GiB` GPU
- `bs=8`: CUDA OOM, log reported `Tried to allocate 382.00 MiB` with only `67.69 MiB` free
- `bs=16`: CUDA OOM, log reported `Tried to allocate 382.00 MiB` with only `201.69 MiB` free

Recommendation:

- use `batch_size=2` for the current stage-1 trainer at `clip_length=8`, resolution `384x672`, and the current conditioning-only freeze policy
- do not raise per-GPU batch size above `2` without model-side memory changes
- if a larger effective batch is needed, add gradient accumulation instead
