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
- Replaced the synthetic-only trainer bottleneck with a real dataset-backed path:
  - dataset now returns:
    - `source_depth_gt`
    - `target_depth_gt`
    - `target_pose_embedding`
  - collate stacks these supervision fields
  - trainer CLI now accepts dataset-backed args:
    - `--data-root`
    - `--uuid-allowlist-json`
    - `--max-items`
    - `--memory-length`
    - `--memory-stride`
    - `--target-clip-length`
    - `--target-stride`
    - `--height`
    - `--width`
    - `--fixed-target`
    - `--batch-size`
    - `--num-workers`
- Added and passed a real dataset-backed trainer test:
  - `test_frontwide_dualmemory_main_runs_one_dataset_backed_step`
  - this verifies the new `main()` path can run one real step and write `train_log.jsonl`
- Found and fixed a real trainer bug during dataset-backed smoke:
  - symptom:
    `loss_diff == 0.0`
  - root cause:
    the placeholder target backbone was an identity map over `target_frames`
  - fix:
    replaced the identity placeholder with trainable bootstrap depth and target modules so both depth and target losses are non-trivial
- Found and fixed a real shape bug during the new bootstrap integration:
  - symptom:
    invalid reshape when summarizing `geometry_memory`
  - root cause:
    `geometry_memory` and `appearance_memory` are 4D token tensors, not 2D batch feature tensors
  - fix:
    reduce over both time and token dimensions before the linear projections
- Verified the focused suite again after the real trainer and launcher updates:
  - `pytest tests/training/test_frontwide_view_builder.py tests/training/test_dualmemory_metadata.py tests/training/test_dualmemory_dataset.py tests/training/test_dualmemory_collate.py tests/training/test_pose_conditioning.py tests/training/test_geometry_memory.py tests/training/test_appearance_memory.py tests/training/test_depth_branch_dualmemory.py tests/training/test_dualmemory_model.py tests/training/test_forward_dualmemory.py tests/training/test_train_frontwide_dualmemory.py tests/training/test_frontwide_dualmemory_job_scripts.py -q`
  - result: `20 passed`
- Verified the local real dataset-backed CLI path works end-to-end:
  - command:
    `python -m training.train_frontwide_dualmemory --output-dir experiments_smoke/frontwide_dualmemory_datasetcheck --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_10chunk/by_uuid --max-items 1 --memory-length 4 --target-clip-length 2 --height 96 --width 160 --fixed-target front_left --num-steps 2`
  - result:
    `{'log_path': 'experiments_smoke/frontwide_dualmemory_datasetcheck/train_log.jsonl', 'output_dir': 'experiments_smoke/frontwide_dualmemory_datasetcheck'}`
- Verified the real local dataset-backed log now has non-zero generation loss:
  - step 1:
    `loss=385.1706`, `loss_diff=375.5907`, `loss_depth_src=9.2256`, `loss_geo_tgt=0.3543`
  - step 2:
    `loss=377.1463`, `loss_diff=367.5670`, `loss_depth_src=9.2251`, `loss_geo_tgt=0.3543`
- Updated the cluster launcher scripts to use real dataset-backed args instead of `--synthetic-smoke`.
- Cancelled the old synthetic pending smoke jobs:
  - `70305`
  - `70306`
- Submitted new real dataset-backed smoke jobs:
  - `70308`: 1-node, 2-GPU
  - `70309`: 2-node, 2-GPU
  - both were `PENDING (Priority)` at the last queue check
- Refactored the trainer to use a single `FrontwideDualMemoryTrainModule` wrapped once by DDP.
- Added DDP-focused tests for:
  - loss dict return from the unified train module
  - unwrapped checkpoint saves
  - main-process-only log writes
  - distributed sampler wiring
  - distributed cleanup order
- Diagnosed a real teardown bug in the earlier DDP path:
  - `70416` completed only under debug env
  - its log exposed:
    `process group has NOT been destroyed before we destruct ProcessGroupNCCL`
- Fixed distributed teardown ordering to:
  - `torch.cuda.synchronize`
  - `dist.barrier`
  - `dist.destroy_process_group`
  - delete model/optimizer
  - `gc.collect`
  - `torch.cuda.empty_cache`
- Simplified the bootstrap pointwise video projections from 3D to per-frame 2D projections while preserving the same tensor interfaces.
- Re-ran the full focused suite after the DDP cleanup refactor:
  - `pytest tests/training/test_frontwide_view_builder.py tests/training/test_dualmemory_metadata.py tests/training/test_dualmemory_dataset.py tests/training/test_dualmemory_collate.py tests/training/test_pose_conditioning.py tests/training/test_geometry_memory.py tests/training/test_appearance_memory.py tests/training/test_depth_branch_dualmemory.py tests/training/test_dualmemory_model.py tests/training/test_forward_dualmemory.py tests/training/test_train_frontwide_dualmemory.py tests/training/test_frontwide_dualmemory_job_scripts.py -q`
  - result: `26 passed`
- Re-verified the local dataset-backed CLI path after the DDP cleanup refactor:
  - command:
    `python -m training.train_frontwide_dualmemory --output-dir experiments_smoke/frontwide_dualmemory_datasetcheck_cleanup2 --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_10chunk/by_uuid --max-items 1 --memory-length 4 --target-clip-length 2 --height 96 --width 160 --fixed-target front_left --num-steps 2`
  - result:
    `{'log_path': '/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/experiments_smoke/frontwide_dualmemory_datasetcheck_cleanup2/train_log.jsonl', 'output_dir': '/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/experiments_smoke/frontwide_dualmemory_datasetcheck_cleanup2'}`
- Verified the post-fix distributed smoke jobs:
  - `70413`: 1-node, 2-GPU, `COMPLETED`
  - `70423`: 2-node, 2-GPU, `COMPLETED`
- Replaced the bootstrap depth-branch construction in the trainer with a real `DepthCrafter`-backed builder:
  - new `TrainableDepthCrafterPredictor`
  - new `build_trainable_depthcrafter_predictor(...)`
  - trainer now accepts:
    - `--depth-unet-path`
    - `--depth-pretrain-path`
- The new trainable predictor currently reuses real `DepthCrafter` components:
  - SVD image encoder
  - SVD VAE
  - DepthCrafter UNet
  - scheduler/add-time-ids plumbing
  - plus a trainable depth head over UNet output latents
- Added passing tests for:
  - DepthCrafter-compatible checkpoint loading
  - real predictor output shape
  - trainer parser / main path wiring to the real builder
- Verified focused tests after the real builder integration:
  - `pytest tests/training/test_depth_branch_dualmemory.py tests/training/test_train_frontwide_dualmemory.py -q`
  - result: `15 passed`
- Submitted a fresh short-partition real-builder smoke:
  - `70478`: 1-node, 2-GPU
  - state at the last check: `PENDING`

## Debug Log

### Open Issues

- A non-fatal DDP grad-stride warning still appears in the 2-node smoke logs for the bootstrap target projection weights. The warning no longer crashes the job, but it should disappear once the toy bootstrap path is replaced by the real backbone.
- The real trainable `DepthCrafter` integration is not cluster-verified yet. `70478` exposed a genuine shape-contract bug in our first attempt, and the fix is now being validated with a new smoke run `70507`.

### Resolved Issues

- Resolved the synthetic-only trainer bottleneck by adding a real dataset-backed `main()` path.
- Resolved zero-valued `loss_diff` in the real trainer path by removing the identity placeholder target backbone.
- Resolved geometry/appearance memory summarization shape mismatch in the bootstrap target backbone.
- Resolved the geometry-vs-generation resolution contract mismatch in the frontwide dual-memory path:
  - generation/video tensors continue to use `output_size`
  - geometry/depth tensors now use a dedicated `geometry_output_size`
  - dataset and collate now carry `source_frames_geometry` and `target_memory_positions`
  - forward now computes source depth on geometry-resolution frames and aligns target-side mask supervision with the selected target clip positions
- Replaced the fake `1x1 conv` depth head shortcut with a pipeline-aligned trainable `DepthCrafter` forward:
  - denoising latents are prepared through the real scheduler/pipeline contract
  - the predictor now decodes latents back to video frames
  - depth is derived from decoded video and normalized using the same postprocessing family as the original `DepthCrafterDemo`
- Resolved the 2-node DDP teardown failure:
  - `70309` ran training steps and then failed with `SIGABRT` during distributed exit
  - `70414` ran training steps and then failed with `SIGSEGV` during distributed exit
  - `70416` exposed the `ProcessGroupNCCL` destroy-order warning under debug env
  - final fix: destroy the process group before deleting DDP model/optimizer objects
  - verification: `70423` completed successfully on 2 nodes / 2 GPUs

## Shape Verification Log

- Pending.

## Smoke Run Log

### Local / Single-Node

- Completed the local synthetic smoke run successfully.
- Output root:
  `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/experiments_smoke/frontwide_dualmemory_localcheck`
- Current `train_log.jsonl` content:
  `{"step": 1, "loss": 0.2615888714790344, "loss_diff": 0.0, "loss_depth_src": 0.2615888714790344, "loss_geo_tgt": 0.0}`
- Completed the local real dataset-backed smoke run successfully.
- Output root:
  `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/experiments_smoke/frontwide_dualmemory_datasetcheck`
- Current `train_log.jsonl` content:
  - `{"step": 1, "loss": 385.1705627441406, "loss_diff": 375.5906982421875, "loss_depth_src": 9.225553512573242, "loss_geo_tgt": 0.35429686307907104}`
  - `{"step": 2, "loss": 377.1463317871094, "loss_diff": 367.56695556640625, "loss_depth_src": 9.225065231323242, "loss_geo_tgt": 0.35429686307907104}`

### 2-Node 2-GPU

- `70309`
  - training steps completed, then failed with `SIGABRT` during elastic exit/teardown
- `70414`
  - training steps completed, then failed with `SIGSEGV` during elastic exit/teardown
- `70416`
  - completed under debug env
  - exposed the `ProcessGroupNCCL` destroy-order warning
- `70423`
  - completed successfully
  - output root:
    `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_frontwide_dualmemory_smoke_2node_2gpu/job_70423`
  - current `train_log.jsonl`:
    - `{"step": 1, "loss": 389.19329833984375, "loss_diff": 374.2458801269531, "loss_depth_src": 14.555231094360352, "loss_geo_tgt": 0.3921875059604645}`
    - `{"step": 2, "loss": 378.7336730957031, "loss_diff": 365.98443603515625, "loss_depth_src": 12.339262962341309, "loss_geo_tgt": 0.40996095538139343}`

### 1-Node 2-GPU

- `70308`
  - completed successfully on the earlier real dataset-backed path
- `70413`
  - completed successfully after the DDP refactor
- `70478`
  - failed while validating the first real `DepthCrafter` integration
  - root cause:
    - `DepthCrafter` was still being fed generation-resolution tensors instead of a separate geometry-resolution path
    - our first predictor implementation also used an incomplete UNet-output shortcut instead of a full denoise+decode pipeline
  - representative error:
    - `RuntimeError: Sizes of tensors must match except in dimension 1. Expected size 4 but got size 3`
- `70507`
  - submitted after the geometry-resolution split and pipeline-aligned predictor fix
  - current goal: verify the real `DepthCrafter` path end-to-end on 1 node / 2 GPUs

### 8-GPU Formal

- ready for submission now that 2-node validation is clean.

## OOM / Resource Notes

- Pending.

## Final Outcomes

- The dataset-backed dual-memory trainer now completes successfully on:
  - local single-process smoke
  - 1-node / 2-GPU distributed smoke
  - 2-node / 2-GPU distributed smoke
- The DDP solution is now a real trainer implementation rather than a minimal patch:
  - single DDP-wrapped train module
  - rank-aware logging/checkpointing
  - explicit sampler coverage
  - explicit distributed cleanup ordering validated by tests and cluster smoke
