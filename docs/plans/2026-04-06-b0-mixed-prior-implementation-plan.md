# B0 Mixed-Prior Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a B0 training mode that can build rig-conditioned training samples from either lidar depth or off-the-shelf DepthCrafter depth, then validate it with a real 1-node/1-GPU smoke run.

**Architecture:** Extend the existing stage-1 dataset so one sample can choose its geometry prior source at runtime without changing the downstream model-facing batch contract. Keep the current training loop and loss path intact, add just enough config/CLI metadata to select or mix prior sources, then prove the path works with targeted tests and a GPU smoke.

**Tech Stack:** Python, PyTorch, decord, diffusers, existing TrajectoryCrafter training stack, Slurm

---

### Task 1: Define The B0 Batch Contract

**Files:**
- Modify: `training/config.py`
- Modify: `training/dataset_rig_stage1.py`
- Modify: `training/collate.py`
- Test: `tests/training/test_b0_prior_selection.py`

- [ ] **Step 1: Write the failing test**

Create tests that assert:
- dataset items expose `prior_source`
- `prior_source=lidar` returns the lidar-based warp
- collate preserves `prior_source` strings per batch

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/training/test_b0_prior_selection.py -v`
Expected: FAIL because B0 prior metadata is not implemented yet.

- [ ] **Step 3: Write minimal implementation**

Add config fields for:
- prior mode (`lidar`, `depthcrafter`, `mixed`)
- depthcrafter mixing probability

Update the dataset and collator so each returned sample includes:
- `prior_source`
- a single active `warp_render`
- a single active `warp_mask`

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/training/test_b0_prior_selection.py -v`
Expected: PASS

### Task 2: Add Off-The-Shelf DepthCrafter Prior Generation

**Files:**
- Modify: `training/geometry_rig.py`
- Modify: `training/dataset_rig_stage1.py`
- Test: `tests/training/test_b0_prior_selection.py`

- [ ] **Step 1: Write the failing test**

Add a test that patches the depth estimator path and asserts a `depthcrafter` sample:
- uses the estimator output as `source_depth`
- still produces the same tensor shapes for `warp_render` and `warp_mask`

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/training/test_b0_prior_selection.py::test_dataset_can_build_depthcrafter_prior -v`
Expected: FAIL because the depthcrafter prior path does not exist yet.

- [ ] **Step 3: Write minimal implementation**

Add a helper that:
- converts resized source frames into the `DepthCrafterDemo.infer()` input format
- lazily instantiates the off-the-shelf depth model
- returns a resized depth clip compatible with the existing warp builder

Wire the dataset so `prior_mode=depthcrafter` or the mixed branch can call it.

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/training/test_b0_prior_selection.py -v`
Expected: PASS

### Task 3: Expose B0 From The Training CLI

**Files:**
- Modify: `training/train_stage1.py`
- Modify: `training/forward_stage1.py`
- Modify: `docs/front_lr_b0_a_b1_execution_notes.md`
- Modify: `docs/stage1_finetune_and_infer_guide.md`
- Test: `tests/training/test_b0_cli.py`

- [ ] **Step 1: Write the failing test**

Create CLI tests that assert:
- `train_stage1.py --prior-mode depthcrafter`
- `train_stage1.py --prior-mode mixed --depthcrafter-prior-prob 0.3`
parse cleanly into the data config

- [ ] **Step 2: Run test to verify it fails**

Run: `pytest tests/training/test_b0_cli.py -v`
Expected: FAIL because the CLI flags are missing.

- [ ] **Step 3: Write minimal implementation**

Add CLI flags and thread them into `Stage1RigDataConfig`.
Document the recommended B0 smoke command for:
- lidar-only
- depthcrafter-only
- mixed

- [ ] **Step 4: Run test to verify it passes**

Run: `pytest tests/training/test_b0_cli.py -v`
Expected: PASS

### Task 4: Prove B0 On A Real GPU

**Files:**
- Create: `jobs/submit_trajcrafter_b0_mixed_smoke_short_1x1.sbatch`
- Modify: `docs/stage1_finetune_and_infer_guide.md`

- [ ] **Step 1: Run the focused test suite**

Run: `pytest tests/training/test_b0_prior_selection.py tests/training/test_b0_cli.py tests/training -v`
Expected: PASS

- [ ] **Step 2: Submit a 1-node/1-GPU smoke**

Run the B0 smoke with:
- `prior_mode=mixed`
- `depthcrafter_prior_prob=0.5`
- `num_workers=0`
- `batch_size=1`

Expected: a completed Slurm job with a train log and preview artifact.

- [ ] **Step 3: Iterate until smoke passes**

If the job fails:
- inspect Slurm logs
- patch the smallest failing layer
- rerun the smoke

- [ ] **Step 4: Record the validated command**

Add the final working Slurm command, job id, and output paths to the guide doc.
