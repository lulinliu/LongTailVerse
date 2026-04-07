# Front-Wide to Front-Left/Right Dual-Memory Video Generation Design

## Goal

Build a new training and inference path that generates `front_left` and `front_right` driving videos from a single `front_wide` source video under a fixed multi-camera rig.

This v1 is intentionally scoped to:

- source camera: `front_wide`
- target cameras: `front_left`, `front_right`
- geometry source in forward pass: `DepthCrafter`
- LiDAR usage: supervision and evaluation only
- target backbone: reuse the current `TrajectoryCrafter / CogVideoX-Fun` diffusion backbone

The purpose of this design is to replace raw source-reference conditioning with a stronger dual-memory representation that is better suited for large-baseline, low-overlap view transfer.

## Why This Design

The current stage-1 rig-conditioned path uses:

- source frames
- depth prior
- source-to-target warp render and mask
- target diffusion denoising supervision

That path is useful as a baseline, but it is still fundamentally organized around sparse target-side reprojection. When overlap is small, sparse render alone becomes too weak to carry target generation.

The new design keeps geometry, but changes its role:

- geometry is used to build a source-derived scene memory
- raw source appearance is preserved in a separate appearance memory
- the target stream queries both memories

This makes the model less dependent on direct source-target overlap and better aligned with the fixed-rig, low-overlap driving setting.

## Scope

### In Scope

- New trainer and model path for dual-memory generation
- New task-specific data view built mostly from symlinks
- New smoke and formal training scripts
- Shape-safe debugging flow from local forward to distributed smoke
- Ongoing experiment/debug report while implementation proceeds

### Out of Scope for v1

- Arbitrary free-camera trajectory generation as a training target
- Replacing the diffusion backbone
- Copying large datasets or caches
- Using LiDAR as a forward-time generation input

## Data Assumptions

Current working dataset for v1 is the existing intersection bundle:

- bundle root:
  `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/posttrain_symlink_bundle_b0/fullseq_h_576_w_1024`
- current intersected sample count:
  `135`

Observed source sequence length distribution for these samples:

- minimum: `600`
- maximum: `605`
- median: `605`

This means the data should be treated as long-video data with random clip sampling, not short fixed clips.

## System Overview

The new system contains five logical modules.

### 1. Depth Branch

Input:

- source `front_wide` RGB clip

Output:

- predicted source depth sequence `D_s_pred`

Implementation policy:

- initialize from `DepthCrafter`
- keep `DepthCrafter` in the system
- fine-tune it jointly in this new path

Supervision:

- `source` LiDAR GT depth only

### 2. Geometry Memory Builder

Input:

- `I_s`
- `D_s_pred`
- source intrinsics/extrinsics
- target intrinsics/extrinsics
- ego motion / timestamps

Operations:

- lift source pixels to 3D
- aggregate across time
- build geometry-aware source scene memory
- derive sparse target anchor render `R_t`
- derive target validity mask `M_t`

Output:

- geometry memory tokens
- `R_t`
- `M_t`

### 3. Appearance Memory Builder

Input:

- source RGB clip or source visual latents/features

Purpose:

- preserve semantics, appearance, texture, scene style, and motion priors
- provide useful conditioning even when direct overlap is weak

Output:

- appearance memory tokens

### 4. Target Diffusion Stream

This reuses the current `TrajectoryCrafter / CogVideoX-Fun` target video diffusion backbone as the main generation stream.

Input:

- noisy target latents
- `R_t`
- `M_t`
- target camera pose / extrinsic embedding

Conditioning:

- cross-attend to geometry memory
- cross-attend to appearance memory

Output:

- target video prediction for `front_left` or `front_right`

### 5. Supervision Heads

Used during training only:

- source depth supervision
- target-side geometry consistency supervision
- target RGB video denoising supervision

## Conditioning Design

### Source Camera

Always fixed to:

- `front_wide`

### Target Cameras

Training targets limited to:

- `front_left`
- `front_right`

### Camera Parameter Interface

Even though v1 only trains on `front_left/right`, the model interface should already accept continuous target camera information:

- pose embedding
- extrinsic-derived embedding
- optionally intrinsics-derived embedding

This keeps the interface forward-compatible with future expansion beyond discrete camera tokens.

## Depth and LiDAR Policy

### Forward-Time Geometry Input

Forward pass should use:

- `DepthCrafter`-initialized and jointly fine-tuned depth branch output

### LiDAR Usage

LiDAR should **not** be part of the main generation input path.

LiDAR is used for:

- source depth supervision
- target geometry consistency supervision
- support-quality analysis and debugging
- validation metrics

This preserves train-test consistency better than feeding GT LiDAR into forward-time rendering.

## Sampling Strategy

The current data is long. v1 should not use a single short clip for both memory and generation.

Instead, use two time scales:

### Source Memory Window

Recommended default:

- `memory_length = 64`
- `memory_stride = 2`

This gives the source-side memory builder enough temporal coverage to accumulate useful geometry and appearance cues.

### Target Generation Clip

Recommended default:

- `target_clip_length = 16`
- `target_stride = 2`

This keeps the target diffusion workload manageable while still covering a meaningful temporal chunk.

### Start Index

For each sample:

- pick a random start index for the memory window
- choose the target generation clip inside that window, or aligned to a chosen subrange within it

This is preferable to treating the whole 600-frame sequence as one monolithic sample.

## Loss Design

v1 should be anchored by a small number of strong losses instead of many weak ones.

### Primary Loss

- `L_diff`: latent diffusion denoising loss on target video

This is the main training objective.

### Depth Supervision

- `L_depth_src`: supervise `D_s_pred` against source LiDAR GT depth

### Geometry Supervision

- `L_geo_tgt`: target-side geometry consistency against target LiDAR-derived depth

This uses target GT depth only for supervision, not as a generation input.

### Deferred Losses

The following should not be central in the first stable implementation:

- heavy RGB reconstruction
- heavy LPIPS
- heavy temporal auxiliary losses

These can be added later after the main path is stable.

## Data Structure

Create a new task-specific symlink-first data view under the repo, for example:

- `TrajectoryCrafter/data_views/frontwide_to_frlr_v1/`

Recommended structure:

- `by_uuid/<uuid> -> original by_uuid directory`
- `depthcrafter_cache/fullseq_h_576_w_1024/<uuid> -> original cache`
- `lidar_cache/fullseq_h_576_w_1024/<uuid> -> original cache`
- `splits/train_uuids.json`
- `splits/val_uuids.json`
- `metadata/source_camera.json`
- `metadata/target_cameras.json`
- `metadata/task_config.json`

This view should contain only samples that have:

- source/target videos
- calibration
- `DepthCrafter` cache
- LiDAR supervision

No large copies should be made unless absolutely necessary.

## Reuse Policy

The implementation should reuse existing components where practical:

- `training/rig_parquet.py`
- `training/geometry_rig.py`
- cache readers and UUID filtering logic
- current sbatch / smoke-run patterns
- current backbone loading utilities

New logic should live in a new path instead of being mixed into the existing stage-1 path.

## Implementation Plan Shape

Implementation should proceed in this order:

1. New dataset view and metadata plumbing
2. New dual-memory dataset and collate path
3. Target pose / extrinsic embedding plumbing
4. Geometry memory builder
5. Appearance memory builder
6. Dual-memory cross-attention integration into target backbone
7. New trainer
8. Local forward/backward shape smoke
9. 1-node smoke
10. 2-node, 2-GPU smoke
11. 8-GPU formal job

## Debug and OOM Policy

Implementation success criteria are not "code exists"; they are:

- shapes are correct
- forward and backward run
- checkpointing works
- distributed training works
- smoke jobs finish without structural bugs

If OOM occurs, adjust in this order:

1. reduce `memory_length`
2. reduce per-GPU batch size
3. add or increase grad accumulation
4. reduce geometry resolution only if necessary
5. reduce target clip length only as a later fallback

The default behavior during implementation should be persistent debugging and repeated node allocation until the path is stable.

## Recommended Initial Training Parameters

For the current `135`-sample long-video intersection set:

### Core Defaults

- source camera: `front_wide`
- target cameras: `front_left`, `front_right`
- target clip length: `16`
- source memory length: `64`
- target resolution: `384 x 672`
- geometry resolution: `576 x 1024`

### 2-Node Smoke

- nodes: `2`
- GPUs per node: `2`
- per-GPU batch size: `1`
- global batch size: `4`
- grad accumulation: `1`
- steps: `200`
- preview every: `25`
- save every: `100`

### 8-GPU Formal First Run

- total GPUs: `8`
- per-GPU batch size: `1`
- initial steps: `3000-5000`
- use early monitoring before attempting a much longer run

## Why This v1 Is Worth Doing

This design is a strong first version because it:

- matches the fixed-rig, low-overlap setting
- uses only one source camera
- keeps the interface future-compatible with continuous target poses
- reuses the current strong diffusion backbone
- keeps data handling storage-efficient via symlinks
- uses LiDAR where it is most principled: supervision, not forward-time cheating

## Approval Gate

After this spec is approved, the next step is:

- write the implementation plan
- then implement
- keep a running experiment/debug report during implementation and cluster debugging
