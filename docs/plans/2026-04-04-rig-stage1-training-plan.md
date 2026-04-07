# 6-Camera Rig Stage 1 Training Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a first runnable training stack for a TrajectoryCrafter-style model on our 6-camera autonomous-driving rig, with `front` as source and `{cross_left, cross_right}` as targets, using lidar-derived geometry priors.

**Architecture:** Keep the existing TrajectoryCrafter model and conditioning interfaces, but add a new rig-specific training package that constructs synchronized multi-camera clips, lidar-projected front-view depth, front-to-target warp priors, and target-camera conditions. Implement a minimal diffusion training loop that freezes most of the base model and trains the conditioning-related modules first.

**Tech Stack:** Python, PyTorch, diffusers, accelerate, pandas/pyarrow parquet IO, torchvision/decord/OpenCV, existing TrajectoryCrafter model code.

---

## File Structure

**Create:**
- `training/__init__.py`
- `training/config.py`
- `training/camera_ids.py`
- `training/rig_parquet.py`
- `training/geometry_rig.py`
- `training/dataset_rig_stage1.py`
- `training/collate.py`
- `training/freeze.py`
- `training/forward_stage1.py`
- `training/train_stage1.py`
- `training/validate_stage1.py`
- `tests/training/test_camera_ids.py`
- `tests/training/test_rig_metadata_smoke.py`
- `tests/training/test_geometry_shapes.py`
- `tests/training/test_collate_shapes.py`
- `docs/rig_stage1_train_usage.md`

**Modify:**
- `requirements.txt`

**Reference only:**
- `demo.py`
- `models/pipeline_trajectorycrafter.py`
- `models/crosstransformer3d.py`
- `models/autoencoder_magvit.py`
- `docs/6cam_rig_finetune_notes.md`

## Stage Roadmap

### Stage 0: Planning and Scope Lock

**Files:**
- Modify: `docs/plans/2026-04-04-rig-stage1-training-plan.md`

- [x] **Step 1: Write the implementation plan**

Create this plan document and lock the current scope:
- source fixed to `front`
- targets limited to `cross_left` and `cross_right`
- lidar provides depth prior
- stage 1 trains conditioning-related modules only

- [x] **Step 2: Save the plan in repo docs**

Path:
- `docs/plans/2026-04-04-rig-stage1-training-plan.md`

Expected:
- plan is versioned and implementation is traceable

### Stage 1: Metadata and Camera Mapping

**Files:**
- Create: `training/camera_ids.py`
- Create: `training/rig_parquet.py`
- Test: `tests/training/test_camera_ids.py`
- Test: `tests/training/test_rig_metadata_smoke.py`

- [ ] **Step 1: Write failing camera-id mapping test**

Test behavior:
- known source camera resolves to a stable canonical name
- known target cameras resolve to stable ids
- stage-1 allowed target set is exactly `{cross_left, cross_right}`

- [ ] **Step 2: Run mapping test and verify it fails**

Run:
```bash
pytest tests/training/test_camera_ids.py -v
```

Expected:
- FAIL because `training/camera_ids.py` does not yet exist

- [ ] **Step 3: Implement camera canonicalization and stage-1 target map**

Add:
- canonical camera names
- `front` source mapping
- `cross_left/right` target ids
- helper validation functions

- [ ] **Step 4: Re-run mapping test**

Run:
```bash
pytest tests/training/test_camera_ids.py -v
```

Expected:
- PASS

- [ ] **Step 5: Write failing metadata smoke test**

Test behavior:
- can locate one `uuid`
- can discover front and cross camera video/timestamp/calibration paths
- can read one metadata item without crashing

- [ ] **Step 6: Run smoke test and verify it fails**

Run:
```bash
pytest tests/training/test_rig_metadata_smoke.py -v
```

Expected:
- FAIL because parquet loader/indexer not yet implemented

- [ ] **Step 7: Implement parquet metadata loader**

Add:
- uuid discovery
- path resolution for video/timestamps/lidar/calibration
- light-weight parquet readers for timestamps and camera calibration

- [ ] **Step 8: Re-run metadata smoke test**

Run:
```bash
pytest tests/training/test_rig_metadata_smoke.py -v
```

Expected:
- PASS

### Stage 2: Geometry Prior Construction

**Files:**
- Create: `training/geometry_rig.py`
- Test: `tests/training/test_geometry_shapes.py`

- [ ] **Step 1: Write failing geometry-shape test**

Test behavior:
- lidar/front geometry helper returns tensors with expected shape contracts
- warp render and warp mask align with source/target frame count

- [ ] **Step 2: Run geometry test and verify it fails**

Run:
```bash
pytest tests/training/test_geometry_shapes.py -v
```

Expected:
- FAIL because geometry helpers do not yet exist

- [ ] **Step 3: Implement stage-1 geometry helpers**

Add minimal functions for:
- selecting synchronized frame indices
- projecting lidar into front camera depth
- building rough target warp render
- building warp validity mask

Constraints:
- prefer simple, debuggable implementations first
- optimize later only if needed

- [ ] **Step 4: Re-run geometry test**

Run:
```bash
pytest tests/training/test_geometry_shapes.py -v
```

Expected:
- PASS

### Stage 3: Dataset and Collator

**Files:**
- Create: `training/dataset_rig_stage1.py`
- Create: `training/collate.py`
- Create: `training/config.py`
- Test: `tests/training/test_collate_shapes.py`

- [ ] **Step 1: Write failing collate-shape test**

Test behavior:
- dataset item contains required keys
- collator batches source/target/depth/warp tensors correctly
- target camera ids batch correctly

- [ ] **Step 2: Run collate test and verify it fails**

Run:
```bash
pytest tests/training/test_collate_shapes.py -v
```

Expected:
- FAIL because dataset/collator not yet implemented

- [ ] **Step 3: Implement stage-1 dataset**

Dataset responsibilities:
- choose one uuid
- source fixed as front
- target sampled from `cross_left/right`
- sample synchronized clip of length `T`
- construct:
  - `source_frames`
  - `target_frames`
  - `source_depth`
  - `warp_render`
  - `warp_mask`
  - `target_camera_id`

- [ ] **Step 4: Implement collator and config dataclasses**

Collator responsibilities:
- stack tensors
- preserve metadata
- surface batch-level shapes cleanly

- [ ] **Step 5: Re-run collate test**

Run:
```bash
pytest tests/training/test_collate_shapes.py -v
```

Expected:
- PASS

### Stage 4: Freeze Policy and Forward Pass

**Files:**
- Create: `training/freeze.py`
- Create: `training/forward_stage1.py`

- [ ] **Step 1: Implement freeze policy helpers**

Define:
- modules to freeze
- modules to train in stage 1
- trainable parameter reporting

Initial recommendation:
- freeze VAE
- freeze text encoder
- freeze BLIP2
- freeze depth estimation path
- freeze most backbone transformer params
- train cross-conditioning and camera-condition related params

- [ ] **Step 2: Implement stage-1 forward wrapper**

Responsibilities:
- encode target frames as training target latents
- encode source reference frames
- transform warp render/mask into model conditions
- build minimal prompt / condition embeddings
- run one diffusion loss step

- [ ] **Step 3: Run a local one-batch dry forward**

Run:
```bash
python -m training.forward_stage1 --smoke
```

Expected:
- one batch loads
- forward pass computes loss without crashing

### Stage 5: Minimal Training Loop (A + B)

**Files:**
- Create: `training/train_stage1.py`
- Create: `training/validate_stage1.py`
- Modify: `requirements.txt`

- [ ] **Step 1: Add any missing training/runtime dependencies**

Only add dependencies that are truly required for:
- parquet IO
- data loading
- validation sample export

- [ ] **Step 2: Implement minimal training loop**

Features:
- config/arg parsing
- dataset + dataloader
- model construction from local checkpoints
- freeze policy application
- optimizer
- gradient accumulation if needed
- periodic checkpoint save

- [ ] **Step 3: Implement validation sample saving**

Validation should save:
- source clip preview
- warp render preview
- warp mask preview
- target GT preview
- if feasible, generated prediction preview

- [ ] **Step 4: Run a one-step training smoke test**

Run:
```bash
python -m training.train_stage1 --smoke --max_steps 1
```

Expected:
- dataloader starts
- one optimizer step finishes
- checkpoint/output directory is created

- [ ] **Step 5: Run a short GPU debug job**

Run:
```bash
python -m training.train_stage1 --max_steps 5
```

Expected:
- stable memory usage
- no shape mismatch
- validation artifacts are produced

### Stage 6: Usage Documentation

**Files:**
- Create: `docs/rig_stage1_train_usage.md`

- [ ] **Step 1: Document how to launch stage-1 training**

Include:
- environment activation
- expected data layout
- smoke-test command
- short training command
- outputs/checkpoints location

- [ ] **Step 2: Verify doc commands against implementation**

Run the exact documented smoke command and confirm it works

## Notes on Reference Scaffold

Reference external project:
- `VideoX-Fun` / former `CogVideoX-Fun`

We will borrow primarily:
- training script organization
- dataset/config separation
- accelerate-style execution pattern

We will not directly copy its dataset assumptions because our rig-conditioned training problem is materially different.

## Inline Execution Choice

The user has already requested that implementation proceed immediately after the plan is written. We will execute inline in this session.

