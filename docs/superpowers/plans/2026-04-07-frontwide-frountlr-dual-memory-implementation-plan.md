# Front-Wide to Front-Left/Right Dual-Memory Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a new dual-memory training and inference path that generates `front_left` and `front_right` target videos from `front_wide` source video using a jointly fine-tuned `DepthCrafter` depth branch, geometry memory, appearance memory, and the existing TrajectoryCrafter/CogVideoX-Fun target backbone.

**Architecture:** Keep the existing stage-1 path intact and add a parallel v1 system with its own dataset, model plumbing, trainer, and launch scripts. The new path uses long source memory windows, short target generation clips, continuous target pose/extrinsic embeddings, a jointly optimized `DepthCrafter` branch, and LiDAR only for source depth and target geometry supervision.

**Tech Stack:** PyTorch, existing TrajectoryCrafter/CogVideoX-Fun backbone, DepthCrafter, pytest, SLURM/sbatch, symlink-first data views, DDP/torchrun

---

## File Structure

### New files

- `training/config_frontwide_dualmemory.py`
  - Task-specific config dataclasses for the new dataset, model, and trainer.
- `training/data_views/build_frontwide_frlr_view.py`
  - Build the task-specific symlink-first data view and train/val splits.
- `training/rig_dualmemory_metadata.py`
  - Front-wide-only metadata loading and target-camera pose/extrinsic packaging.
- `training/dataset_frontwide_dualmemory.py`
  - Long-window source sampling and target clip sampling for the new task.
- `training/collate_frontwide_dualmemory.py`
  - Batch collation for mixed source-window and target-clip tensors.
- `training/depth_branch_dualmemory.py`
  - Jointly trainable DepthCrafter wrapper and source-depth supervision helpers.
- `training/geometry_memory.py`
  - Geometry memory builder, sparse target render generation, and target validity mask creation.
- `training/appearance_memory.py`
  - Source appearance memory encoder and token packing helpers.
- `training/pose_conditioning.py`
  - Continuous target pose/extrinsic embedding helpers.
- `training/dualmemory_model.py`
  - Integration wrapper that combines depth, geometry memory, appearance memory, and target backbone.
- `training/forward_dualmemory.py`
  - Forward pass, target denoising loss, source depth loss, and target geometry loss.
- `training/train_frontwide_dualmemory.py`
  - New trainer entrypoint with checkpointing, logging, and preview hooks.
- `training/validate_frontwide_dualmemory.py`
  - Preview and sanity visualization helpers for the new path.
- `training/run_frontwide_dualmemory_smoke.py`
  - Local/single-node smoke helper for deterministic shape and loss checks.
- `tests/training/test_frontwide_view_builder.py`
  - Tests for symlink view generation and split metadata.
- `tests/training/test_dualmemory_metadata.py`
  - Tests for front-wide metadata and target pose packaging.
- `tests/training/test_dualmemory_dataset.py`
  - Tests for long-window sampling and target clip extraction.
- `tests/training/test_dualmemory_collate.py`
  - Tests for batch shapes.
- `tests/training/test_geometry_memory.py`
  - Tests for geometry memory tensors, sparse render, and mask shapes.
- `tests/training/test_appearance_memory.py`
  - Tests for appearance memory token packing.
- `tests/training/test_pose_conditioning.py`
  - Tests for continuous pose/extrinsic embeddings.
- `tests/training/test_forward_dualmemory.py`
  - Tests for forward pass outputs and loss dictionary shape.
- `tests/training/test_train_frontwide_dualmemory.py`
  - Tests for checkpointing/logging/main trainer plumbing.
- `jobs/submit_frontwide_dualmemory_smoke_1node_2gpu.sbatch`
  - First cluster smoke launcher.
- `jobs/submit_frontwide_dualmemory_smoke_2node_2gpu.sbatch`
  - Required 2-node smoke launcher.
- `jobs/submit_frontwide_dualmemory_train_8gpu.sbatch`
  - First formal 8-GPU launcher.

### Existing files to modify

- `requirements.txt`
  - Add any missing runtime dependencies needed by the new trainer path.
- `models/crosstransformer3d.py`
  - Add optional dual-memory cross-attention interfaces without breaking existing paths.
- `models/pipeline_trajectorycrafter.py`
  - Reuse or lightly extend latent preparation helpers for the new target stream.
- `training/distributed.py`
  - Reuse existing distributed utilities if needed by the new trainer.
- `docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md`
  - Append progress, debugging notes, OOM changes, and smoke results throughout implementation.

### Existing files to reference

- `docs/superpowers/specs/2026-04-07-frontwide-frountlr-dual-memory-design.md`
- `training/rig_parquet.py`
- `training/geometry_rig.py`
- `training/depthcrafter_cache.py`
- `training/train_stage1.py`
- `training/forward_stage1.py`
- `jobs/submit_trajcrafter_b0_mixed_train_long_16nodes_4gpu.sbatch`

## Task 1: Build the task-specific data view

**Files:**
- Create: `training/data_views/build_frontwide_frlr_view.py`
- Test: `tests/training/test_frontwide_view_builder.py`
- Update report: `docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md`

- [ ] **Step 1: Write the failing tests**

Cover:

- the builder creates a symlink-first view rooted at `data_views/frontwide_to_frlr_v1`
- only samples with `by_uuid`, `DepthCrafter`, and `lidar` supervision are included
- output metadata pins source camera to `front_wide`
- output metadata restricts targets to `front_left` and `front_right`

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
cd /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter
pytest tests/training/test_frontwide_view_builder.py -v
```

Expected:

- FAIL because the builder does not exist yet

- [ ] **Step 3: Implement the minimal builder**

Implement:

- symlink creation
- UUID filtering
- train/val split file generation
- source/target metadata files

Keep it minimal:

- no data copies
- no camera choices beyond `front_wide -> front_left/right`

- [ ] **Step 4: Re-run the targeted test**

Run the same pytest command and confirm PASS.

- [ ] **Step 5: Update the implementation report**

Record:

- data-view root path
- sample count
- any dropped UUID reasons

- [ ] **Step 6: Commit**

```bash
git add training/data_views/build_frontwide_frlr_view.py tests/training/test_frontwide_view_builder.py docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md
git commit -m "feat: add frontwide-to-frlr symlink data view builder"
```

## Task 2: Add metadata, sampling config, and dataset plumbing

**Files:**
- Create: `training/config_frontwide_dualmemory.py`
- Create: `training/rig_dualmemory_metadata.py`
- Create: `training/dataset_frontwide_dualmemory.py`
- Create: `training/collate_frontwide_dualmemory.py`
- Test: `tests/training/test_dualmemory_metadata.py`
- Test: `tests/training/test_dualmemory_dataset.py`
- Test: `tests/training/test_dualmemory_collate.py`
- Update report: `docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md`

- [ ] **Step 1: Write the failing metadata and sampling tests**

Cover:

- source camera is always `front_wide`
- target camera is sampled only from `front_left/right`
- source memory window uses long-window random sampling
- target generation clip is shorter and aligned inside the source window
- collate produces consistent batch keys and shapes

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/training/test_dualmemory_metadata.py tests/training/test_dualmemory_dataset.py tests/training/test_dualmemory_collate.py -v
```

Expected:

- FAIL because the new dataset stack does not exist yet

- [ ] **Step 3: Implement minimal metadata/config/dataset code**

Implement:

- config dataclasses with `memory_length=64`, `target_clip_length=16`
- front-wide-only metadata loader
- target pose/extrinsic packaging
- dataset item construction
- collate function

- [ ] **Step 4: Re-run the targeted tests**

Run the same pytest command and confirm PASS.

- [ ] **Step 5: Update the implementation report**

Record:

- final default sampling values
- any edge cases discovered in timestamp alignment

- [ ] **Step 6: Commit**

```bash
git add training/config_frontwide_dualmemory.py training/rig_dualmemory_metadata.py training/dataset_frontwide_dualmemory.py training/collate_frontwide_dualmemory.py tests/training/test_dualmemory_metadata.py tests/training/test_dualmemory_dataset.py tests/training/test_dualmemory_collate.py docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md
git commit -m "feat: add frontwide dual-memory dataset and sampling config"
```

## Task 3: Add pose conditioning and memory-building primitives

**Files:**
- Create: `training/pose_conditioning.py`
- Create: `training/geometry_memory.py`
- Create: `training/appearance_memory.py`
- Test: `tests/training/test_pose_conditioning.py`
- Test: `tests/training/test_geometry_memory.py`
- Test: `tests/training/test_appearance_memory.py`
- Update report: `docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md`

- [ ] **Step 1: Write the failing primitive tests**

Cover:

- pose/extrinsic embedding shape and determinism
- geometry memory token shape
- sparse target render and validity mask shape
- appearance memory token shape

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/training/test_pose_conditioning.py tests/training/test_geometry_memory.py tests/training/test_appearance_memory.py -v
```

Expected:

- FAIL because these primitives do not exist yet

- [ ] **Step 3: Implement the minimal primitives**

Implement:

- continuous target pose/extrinsic embedding
- geometry memory builder using source RGB and predicted depth
- sparse target anchor render `R_t`
- target validity mask `M_t`
- appearance memory token encoder/packer

- [ ] **Step 4: Re-run the targeted tests**

Run the same pytest command and confirm PASS.

- [ ] **Step 5: Update the implementation report**

Record:

- geometry memory tensor shapes
- render/mask tensor shapes
- any assumptions about token layout

- [ ] **Step 6: Commit**

```bash
git add training/pose_conditioning.py training/geometry_memory.py training/appearance_memory.py tests/training/test_pose_conditioning.py tests/training/test_geometry_memory.py tests/training/test_appearance_memory.py docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md
git commit -m "feat: add dual-memory geometry and pose conditioning primitives"
```

## Task 4: Add jointly trainable DepthCrafter wrapper

**Files:**
- Create: `training/depth_branch_dualmemory.py`
- Test: `tests/training/test_depth_branch_dualmemory.py`
- Update report: `docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md`

- [ ] **Step 1: Write the failing depth-branch tests**

Cover:

- wrapper loads DepthCrafter-compatible weights
- wrapper returns source-depth predictions with expected shape
- source LiDAR supervision target alignment works
- depth branch parameters are exposed for joint optimization

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/training/test_depth_branch_dualmemory.py -v
```

Expected:

- FAIL because the wrapper does not exist yet

- [ ] **Step 3: Implement the minimal depth branch wrapper**

Implement:

- joint-trainable DepthCrafter module wrapper
- source-depth prediction interface
- source-depth loss helper against LiDAR GT

- [ ] **Step 4: Re-run the targeted test**

Run the same pytest command and confirm PASS.

- [ ] **Step 5: Update the implementation report**

Record:

- load path
- trainable parameter count
- any simplifications needed for smoke

- [ ] **Step 6: Commit**

```bash
git add training/depth_branch_dualmemory.py tests/training/test_depth_branch_dualmemory.py docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md
git commit -m "feat: add jointly trainable depth branch for dual-memory path"
```

## Task 5: Integrate dual-memory conditioning into the target backbone

**Files:**
- Create: `training/dualmemory_model.py`
- Modify: `models/crosstransformer3d.py`
- Modify: `models/pipeline_trajectorycrafter.py`
- Test: `tests/training/test_dualmemory_model.py`
- Update report: `docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md`

- [ ] **Step 1: Write the failing integration tests**

Cover:

- target backbone accepts geometry memory and appearance memory
- target backbone accepts target pose/extrinsic embedding
- no-dualmemory existing code path remains intact
- output shape matches target denoising expectations

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/training/test_dualmemory_model.py -v
```

Expected:

- FAIL because dual-memory integration is not implemented

- [ ] **Step 3: Implement minimal backbone integration**

Implement:

- dual-memory wrapper around the target backbone
- optional geometry-memory cross-attention
- optional appearance-memory cross-attention
- target pose/extrinsic embedding injection

Preserve:

- old paths when dual-memory is unused

- [ ] **Step 4: Re-run the targeted test**

Run the same pytest command and confirm PASS.

- [ ] **Step 5: Update the implementation report**

Record:

- where dual-memory is injected
- any interface choices made to preserve old behavior

- [ ] **Step 6: Commit**

```bash
git add training/dualmemory_model.py models/crosstransformer3d.py models/pipeline_trajectorycrafter.py tests/training/test_dualmemory_model.py docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md
git commit -m "feat: add dual-memory conditioning to target backbone"
```

## Task 6: Add forward pass, losses, and trainer

**Files:**
- Create: `training/forward_dualmemory.py`
- Create: `training/train_frontwide_dualmemory.py`
- Create: `training/validate_frontwide_dualmemory.py`
- Create: `training/run_frontwide_dualmemory_smoke.py`
- Test: `tests/training/test_forward_dualmemory.py`
- Test: `tests/training/test_train_frontwide_dualmemory.py`
- Update report: `docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md`

- [ ] **Step 1: Write the failing forward/trainer tests**

Cover:

- forward returns `L_diff`, `L_depth_src`, and `L_geo_tgt`
- trainer logs and checkpoints correctly
- smoke entrypoint can build a deterministic batch and run one step

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/training/test_forward_dualmemory.py tests/training/test_train_frontwide_dualmemory.py -v
```

Expected:

- FAIL because forward/trainer code does not exist yet

- [ ] **Step 3: Implement the minimal forward/trainer path**

Implement:

- target denoising loss
- source-depth supervision loss
- target-geometry supervision loss
- DDP-aware trainer
- preview/checkpoint helpers
- single-process smoke entrypoint

- [ ] **Step 4: Re-run the targeted tests**

Run the same pytest command and confirm PASS.

- [ ] **Step 5: Update the implementation report**

Record:

- default loss weights
- smoke entrypoint behavior
- checkpoint paths

- [ ] **Step 6: Commit**

```bash
git add training/forward_dualmemory.py training/train_frontwide_dualmemory.py training/validate_frontwide_dualmemory.py training/run_frontwide_dualmemory_smoke.py tests/training/test_forward_dualmemory.py tests/training/test_train_frontwide_dualmemory.py docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md
git commit -m "feat: add frontwide dual-memory forward and trainer"
```

## Task 7: Add launchers and run the local verification suite

**Files:**
- Create: `jobs/submit_frontwide_dualmemory_smoke_1node_2gpu.sbatch`
- Create: `jobs/submit_frontwide_dualmemory_smoke_2node_2gpu.sbatch`
- Create: `jobs/submit_frontwide_dualmemory_train_8gpu.sbatch`
- Modify if needed: `requirements.txt`
- Update report: `docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md`

- [ ] **Step 1: Write the failing launcher tests**

Create or extend:

- `tests/training/test_frontwide_dualmemory_job_scripts.py`

Cover:

- smoke scripts point at the new trainer and task-specific view
- 2-node smoke uses 2 nodes and 2 GPUs total
- 8-GPU script points at the new trainer and output root

- [ ] **Step 2: Run tests to verify failure**

Run:

```bash
pytest tests/training/test_frontwide_dualmemory_job_scripts.py -v
```

Expected:

- FAIL because job scripts do not exist yet

- [ ] **Step 3: Implement the launchers**

Implement:

- 1-node 2-GPU smoke launcher
- 2-node 2-GPU smoke launcher
- first 8-GPU formal launcher

- [ ] **Step 4: Re-run the launcher test**

Run the same pytest command and confirm PASS.

- [ ] **Step 5: Run the focused local verification suite**

Run:

```bash
pytest tests/test_inference_cli.py tests/training -v
```

Expected:

- PASS

- [ ] **Step 6: Update the implementation report**

Record:

- launcher paths
- local verification results
- any parameter changes made for memory or OOM safety

- [ ] **Step 7: Commit**

```bash
git add jobs/submit_frontwide_dualmemory_smoke_1node_2gpu.sbatch jobs/submit_frontwide_dualmemory_smoke_2node_2gpu.sbatch jobs/submit_frontwide_dualmemory_train_8gpu.sbatch tests/training/test_frontwide_dualmemory_job_scripts.py requirements.txt docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md
git commit -m "feat: add frontwide dual-memory launch scripts"
```

## Task 8: Run cluster smoke jobs and stabilize the path

**Files:**
- Runtime: no mandatory new files
- Update report: `docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md`

- [ ] **Step 1: Run a local single-process smoke**

Run:

```bash
python -m training.run_frontwide_dualmemory_smoke
```

Expected:

- one-step forward/backward succeeds

- [ ] **Step 2: Submit the 1-node 2-GPU smoke**

Expected:

- DDP starts
- first checkpoint/logs appear

- [ ] **Step 3: If OOM or shape bugs appear, fix them immediately**

Adjust in order:

- `memory_length`
- per-GPU batch size
- grad accumulation
- geometry resolution

- [ ] **Step 4: Re-run the smoke until stable**

Expected:

- no structural runtime bugs

- [ ] **Step 5: Submit the required 2-node 2-GPU smoke**

Expected:

- multi-node DDP runs
- no rendezvous or shape issues

- [ ] **Step 6: If multi-node bugs appear, fix and re-run until stable**

- [ ] **Step 7: Update the implementation report**

Record:

- job IDs
- node allocations
- OOM changes
- shape bugs and fixes
- final stable smoke settings

- [ ] **Step 8: Commit**

```bash
git add docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md
git commit -m "test: stabilize frontwide dual-memory smoke runs"
```

## Task 9: Submit the first 8-GPU formal job

**Files:**
- Runtime: no mandatory new files
- Update report: `docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md`

- [ ] **Step 1: Verify smoke settings are stable**

Check:

- local smoke
- 1-node smoke
- 2-node smoke

- [ ] **Step 2: Submit the 8-GPU formal job**

Expected:

- job enters queue cleanly
- trainer starts without structural errors

- [ ] **Step 3: Monitor early logs**

Check:

- loss keys are present
- memory usage is sane
- checkpoints and previews appear

- [ ] **Step 4: If issues appear, patch and re-submit**

- [ ] **Step 5: Update the implementation report**

Record:

- job ID
- launch parameters
- early loss behavior
- whether a requeue/resubmit was needed

- [ ] **Step 6: Final commit**

```bash
git add docs/superpowers/reports/2026-04-07-frontwide-frountlr-dual-memory-implementation-report.md
git commit -m "feat: launch frontwide dual-memory 8gpu training"
```
