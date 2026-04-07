# Front-Wide to Front-Left/Right Dual-Memory Implementation Report

## Purpose

This document is the running implementation and debugging report for the new dual-memory training path described in:

- `docs/superpowers/specs/2026-04-07-frontwide-frountlr-dual-memory-design.md`

It should be updated continuously during:

- data-view preparation
- model integration
- shape debugging
- local smoke tests
- cluster smoke runs
- 8-GPU formal training submission

## Task Summary

- source camera: `front_wide`
- target cameras: `front_left`, `front_right`
- memory design: geometry memory + appearance memory
- target backbone: existing `TrajectoryCrafter / CogVideoX-Fun`
- geometry input: `DepthCrafter`
- LiDAR role: supervision only

## Dataset Summary

- current bundle root:
  `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/posttrain_symlink_bundle_b0/fullseq_h_576_w_1024`
- current intersected sample count:
  `135`
- source sequence length range:
  `600-605`

## Implementation Log

### 2026-04-07

- Wrote initial design spec.
- Created this implementation report template.
- Wrote the implementation plan.
- Added the first task-specific symlink-view builder for `front_wide -> front_left/right`.
- Added a focused unit test covering:
  - UUID filtering by missing `DepthCrafter` cache
  - symlink creation for `by_uuid`, `DepthCrafter`, and `lidar`
  - `source_camera.json`
  - `target_cameras.json`
  - train/val split files
- Verified the new builder test passes locally:
  - `pytest tests/training/test_frontwide_view_builder.py -v`
  - result: `1 passed`
- Added the first dual-memory metadata/config/dataset/collate stack.
- Chosen semantic target names for the new path:
  - `front_left`
  - `front_right`
- These map onto the existing raw rig targets:
  - `cross_left`
  - `cross_right`
- Added long-window / short-target-clip sampling with initial verified defaults:
  - source memory window: `memory_length=64`, `memory_stride=2` in config
  - target generation clip: `target_clip_length=16`, `target_stride=2` in config
- Verified the initial metadata/dataset/collate tests pass locally:
  - `pytest tests/training/test_dualmemory_metadata.py tests/training/test_dualmemory_dataset.py tests/training/test_dualmemory_collate.py -v`
  - result: `3 passed`
- Added the first shape-safe primitives for:
  - target pose/extrinsic embedding
  - geometry memory token packing
  - appearance memory token packing
- Current minimal geometry memory implementation is intentionally simple:
  - concatenates source RGB and source depth into token features
  - uses source frames as the initial sparse render placeholder
  - uses positive depth as the initial validity mask
- Verified the primitive tests pass locally:
  - `pytest tests/training/test_pose_conditioning.py tests/training/test_geometry_memory.py tests/training/test_appearance_memory.py -v`
  - result: `3 passed`
- Added the first jointly trainable depth wrapper for the new path.
- Current depth wrapper status:
  - accepts an injected predictor module
  - returns source-depth predictions in `[B, T, 1, H, W]`
  - exposes trainable parameters normally through `nn.Module`
  - supports source-depth supervision through a dedicated helper
- Added the first minimal dual-memory model/forward/trainer chain.
- Current minimal target chain status:
  - dual-memory wrapper can pass geometry memory, appearance memory, and pose embedding into a target backbone
  - forward returns:
    - `loss`
    - `loss_diff`
    - `loss_depth_src`
    - `loss_geo_tgt`
  - trainer can:
    - save checkpoints
    - run one smoke optimization step
    - write `train_log.jsonl`
- Verified these tests pass locally:
  - `pytest tests/training/test_depth_branch_dualmemory.py -v`
  - result: `3 passed`
  - `pytest tests/training/test_dualmemory_model.py tests/training/test_forward_dualmemory.py tests/training/test_train_frontwide_dualmemory.py -v`
  - result: `5 passed`
- Added a CLI-capable synthetic smoke mode to the new trainer entrypoint.
- Added cluster launchers:
  - `submit_frontwide_dualmemory_smoke_1node_2gpu.sbatch`
  - `submit_frontwide_dualmemory_smoke_2node_2gpu.sbatch`
  - `submit_frontwide_dualmemory_train_8gpu.sbatch`
- Verified launcher tests pass locally:
  - `pytest tests/training/test_frontwide_dualmemory_job_scripts.py -v`
  - result: `3 passed`
- Verified the local synthetic smoke path runs end-to-end:
  - command:
    `python -m training.train_frontwide_dualmemory --output-dir experiments_smoke/frontwide_dualmemory_localcheck --num-steps 2 --synthetic-smoke`
  - result:
    `{'log_path': 'experiments_smoke/frontwide_dualmemory_localcheck/train_log.jsonl', 'output_dir': 'experiments_smoke/frontwide_dualmemory_localcheck'}`
- Verified the current focused test suite passes:
  - `pytest tests/training/test_frontwide_view_builder.py tests/training/test_dualmemory_metadata.py tests/training/test_dualmemory_dataset.py tests/training/test_dualmemory_collate.py tests/training/test_pose_conditioning.py tests/training/test_geometry_memory.py tests/training/test_appearance_memory.py tests/training/test_depth_branch_dualmemory.py tests/training/test_dualmemory_model.py tests/training/test_forward_dualmemory.py tests/training/test_train_frontwide_dualmemory.py tests/training/test_frontwide_dualmemory_job_scripts.py -v`
  - result: `18 passed`
- Submitted first synthetic cluster smoke jobs:
  - `70305`: 1-node, 2-GPU
  - `70306`: 2-node, 2-GPU
  - both were `PENDING (Priority)` at the last queue check

## Debug Log

### Open Issues

- The current trainer path is still synthetic-smoke oriented; real dataset-backed training integration is the next major step.

### Resolved Issues

- None yet.

## Shape Verification Log

- Pending.

## Smoke Run Log

### Local / Single-Node

- Completed the local synthetic smoke run successfully.
- Output root:
  `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/experiments_smoke/frontwide_dualmemory_localcheck`
- Current `train_log.jsonl` content:
  `{"step": 1, "loss": 0.2615888714790344, "loss_diff": 0.0, "loss_depth_src": 0.2615888714790344, "loss_geo_tgt": 0.0}`

### 2-Node 2-GPU

- Submitted as job `70306`
- Last observed state: `PENDING (Priority)`

### 1-Node 2-GPU

- Submitted as job `70305`
- Last observed state: `PENDING (Priority)`

### 8-GPU Formal

- Pending.

## OOM / Resource Notes

- Pending.

## Final Outcomes

- Pending.
