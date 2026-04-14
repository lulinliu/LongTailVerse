# Design Doc: RGB-Only Baseline — TrajectoryCrafter Rig Finetune

> **Status**: Active  
> **Author**: Lulin  
> **Last updated**: 2026-04-09  
> **Prerequisite reading**: [6cam_rig_finetune_notes.md](6cam_rig_finetune_notes.md) (long-term vision)

---

## 0. How to Read This Document

This doc is the **single source of truth** for the RGB-only baseline experiment. It is written so that any agent (human or AI) can:

1. Understand **what** we are building and **why**,
2. Know **exactly which files** to touch and which to leave alone,
3. Execute each phase **independently** without needing to ask clarifying questions.

Sections are ordered by dependency: read top-to-bottom when starting from scratch, or jump to the relevant phase if you're picking up mid-flight.

---

## 1. Goal

**One-sentence summary**: Finetune only the cross-conditioning modules of TrajectoryCrafter on our 8,299-UUID driving rig data, using DepthCrafter (monocular) as the sole depth prior — no LiDAR in the forward pass.

**The question this experiment answers**:

> Can the vanilla TrajectoryCrafter cross-attention modules learn `front_wide → cross_left / cross_right` novel-view synthesis when trained on our data with a monocular depth prior?

**Why this matters**: This is the simplest possible baseline (**B0**) in our roadmap. It tells us whether monocular depth is good enough, whether 8K UUIDs is sufficient data, and whether 20K training steps reach convergence. Every later experiment (DepthCrafter finetune, dual-memory, full 6-cam graph) builds on these answers.

---

## 2. Relationship to Long-Term Roadmap

```
  ┌──────────────────────────┐
  │  B0: RGB-Only Baseline   │  ◄── THIS EXPERIMENT
  │  (DepthCrafter prior)    │
  └──────────┬───────────────┘
             │ answers: is monocular depth enough?
             v
  ┌──────────────────────────┐
  │  A: Finetune DepthCrafter│  (if depth quality is the bottleneck)
  └──────────┬───────────────┘
             v
  ┌──────────────────────────┐
  │  B1: Generator + improved│
  │  depth prior             │
  └──────────┬───────────────┘
             v
  ┌──────────────────────────┐
  │  Full 6-Cam World Model  │  (see 6cam_rig_finetune_notes.md)
  │  with View-Graph         │
  └──────────────────────────┘
```

---

## 3. Architecture Overview

### 3.1 What We Train (Trainable Parameters)

Only **two** parameter groups inside `CrossTransformer3DModel`:

| Component | Description | Location |
|---|---|---|
| `ref_patch_embed` | Reference video patch embedding | `models/crosstransformer3d.py` → `RefPatchEmbed` |
| `perceiver_cross_attention` | 15 perceiver blocks (one every 2 transformer layers) | `models/crosstransformer3d.py` |

### 3.2 What We Freeze (Everything Else)

| Component | Checkpoint Path |
|---|---|
| CogVideoX-Fun base (VAE + T5 + main transformer backbone) | `checkpoints/CogVideoX-Fun-V1.1-5b-InP/` |
| TrajectoryCrafter pretrained weights | `checkpoints/TrajectoryCrafter/` |
| DepthCrafter model | `checkpoints/DepthCrafter/` + `checkpoints/stable-video-diffusion-img2vid/` |

Freeze logic is in `training/freeze.py`.

### 3.3 Per-Step Data Flow (What Happens on Each Training Iteration)

```
source video (front_wide)          target video (cross_left or cross_right)
       │                                      │
       v                                      v
  DepthCrafter depth (from cache)       target frames (GT supervision)
       │                                      │
       v                                      │
  warp source → target                        │
  (depth + extrinsics)                        │
       │                                      │
       v                                      │
  warp_render + warp_mask                     │
       │                                      │
       │   source_frames (reference)          │
       │        │                             │
       v        v                             v
  ┌─────────────────────────────────────────────────┐
  │  CrossTransformer3DModel                        │
  │                                                 │
  │  inpaint_latents = VAE(warp_render) + mask      │
  │  cross_latents   = VAE(source_frames[:10])      │
  │  hidden_states   = noise + VAE(target_frames)   │
  │  text            = T5("driving scene from ...")  │
  │                                                 │
  │  Loss = MSE(predicted_noise, true_noise)        │
  └─────────────────────────────────────────────────┘
```

**Key insight**: The diffusion model operates in **latent space**. Source/target frames and warp renders are all encoded by the frozen VAE before entering the transformer.

---

## 4. Data

### 4.1 Dataset Summary

| Item | Value |
|---|---|
| Data root | `/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid` |
| Total UUIDs | **8,299** |
| Frames per UUID | ~605 (30 fps, ~20 seconds) |
| Resolution (raw) | 1920 × 1080 |
| Camera views available | front_wide, cross_left, cross_right, front_tele, rear_left, rear_right, rear_tele (all undistorted) |
| Calibration | intrinsics + extrinsics per UUID (parquet, simplecalib) |
| Source camera | **front_wide** |
| Target cameras | **cross_left**, **cross_right** (alternating by sample index) |

### 4.2 What Needs Offline Preparation

**Only one thing**: DepthCrafter depth cache for 8,299 UUIDs at 384×672, fp16.

Everything else is computed online at training time:

| Item | Status |
|---|---|
| DepthCrafter depth cache (384×672, fp16) | **Must build offline** |
| Video frame reading + resize | Online (`read_video_clip()` + `F.interpolate`) |
| Intrinsics scaling | Online (auto-scaled by `_scaled_intrinsics()` in `geometry_rig.py:93-124`) |
| Extrinsics | Online (physical quantities, resolution-independent) |
| Source→target warp | Online (`build_warp_and_mask()` in `geometry_rig.py`) |
| VAE latent encoding | Online |
| Text caption | Online (fixed prompt template) |

### 4.3 Why Intrinsics/Extrinsics Need No Modification

**Extrinsics** are physical quantities (position + quaternion in vehicle frame). Resolution-independent. Code reads them directly from parquet in `geometry_rig.py:83-90`.

**Intrinsics** (fx, fy, cx, cy) are resolution-dependent, but code auto-scales them at runtime:

```python
# geometry_rig.py:93-124
def _scaled_intrinsics(raw, output_size):
    scale_x = output_size[1] / raw["width"]   # e.g. 672/1920
    scale_y = output_size[0] / raw["height"]   # e.g. 384/1080
    return {"fx": raw["fx"]*scale_x, "fy": raw["fy"]*scale_y, ...}
```

No parquet files need to be edited.

### 4.4 Sampling Strategy

**Per-UUID random window** (Option A from analysis):

```python
__len__ = num_uuids  # 8,299
__getitem__(idx):
    uuid = uuids[idx]
    start = randint(0, 605 - clip_length)  # random every call
    return frames[start : start + clip_length]
```

With 8 GPUs and bs=1: **1 epoch = 1,037 steps**. Over 20K steps → ~19 epochs → each UUID seen ~19 times, each with a different random 8-frame window. This is standard for diffusion training.

**Why not sliding window**: stride=4 yields 1.2M windows; one epoch would consume the entire 20K-step budget. Adjacent windows share 7/8 frames — wasted compute.

---

## 5. DepthCrafter Cache: Build Specification

### 5.1 Output Spec

| Parameter | Value | Rationale |
|---|---|---|
| Resolution | **384 × 672** | = training output_size, avoids resize at train time |
| Storage dtype | **float16** | Depth is a rough prior, not GT; fp16 saves 50% disk |
| Directory layout | `{cache_root}/fullseq_h_384_w_672/{uuid}/front_depth.pt` | Standard cache layout |

Each `.pt` file contains:

```python
{
    "uuid": str,
    "output_size": (384, 672),
    "source_indices": [0, 1, ..., 604],
    "depth_sequence": Tensor,  # shape [605, 1, 384, 672], dtype float16
}
```

### 5.2 Storage Estimate

```
Per UUID: 605 × 384 × 672 × 2 bytes = ~0.29 GB
All 8,299 UUIDs: ~2.4 TB
```

### 5.3 Code Change Required

File: `training/depthcrafter_cache.py`, line ~62:

```python
# BEFORE (fp32):
"depth_sequence": depth_sequence.detach().cpu().float(),

# AFTER (fp16):
"depth_sequence": depth_sequence.detach().cpu().half(),
```

Loading side (`depthcrafter_cache.py:93,123`) already calls `.float()` on load, which auto-upcasts fp16 → fp32. No change needed there.

### 5.4 Build Command

```bash
# Smoke test (single GPU, 5 UUIDs)
python -m training.build_depthcrafter_cache \
  --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid \
  --cache-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/depthcrafter_cache_384x672 \
  --height 384 --width 672 \
  --depth-inference-steps 5 \
  --max-items 5

# Full build (parallelize by splitting UUIDs across GPU jobs)
python -m training.build_depthcrafter_cache \
  --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid \
  --cache-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/depthcrafter_cache_384x672 \
  --height 384 --width 672 \
  --depth-inference-steps 5
```

### 5.5 Compute Time Estimate

Each UUID ≈ 2.5 min on one GPU. Total: ~346 GPU-hours.

| GPUs | Wall-clock time |
|---|---|
| 8 | ~43 hours (1.8 days) |
| 16 | ~22 hours |
| 32 | ~11 hours |

Script supports `overwrite=False` — already-cached UUIDs are skipped automatically. Safe to restart.

---

## 6. Code Changes Required

**Total changes: 2 files, ~4 lines.**

### 6.1 Fix shuffle in DataLoader

File: `training/train_stage1.py` (around line 133-140)

```python
# BEFORE:
sampler = DistributedSampler(dataset, shuffle=False)

# AFTER:
sampler = DistributedSampler(dataset, shuffle=True) if dist_state.enabled else None
dataloader = DataLoader(
    dataset,
    batch_size=args.batch_size,
    shuffle=(sampler is None),  # True when no DDP, False when DDP (sampler handles it)
    num_workers=args.num_workers,
    collate_fn=stage1_rig_collate,
    sampler=sampler,
)
```

**Why**: Without shuffle, consecutive batches hit alphabetically-ordered UUIDs with correlated content. With shuffle, every batch is a random UUID with a random window — proper i.i.d. sampling.

### 6.2 DepthCrafter cache save precision

File: `training/depthcrafter_cache.py` (line ~62)

Change `.float()` → `.half()` as described in Section 5.3.

### 6.3 Files NOT to Change

| File | Why leave it alone |
|---|---|
| `training/dataset_rig_stage1.py` | Dataset logic already supports 8K UUIDs with per-UUID random window |
| `training/geometry_rig.py` | Intrinsics auto-scale; extrinsics are resolution-independent |
| `training/rig_parquet.py` | Metadata discovery works for any UUID count |
| `training/forward_stage1.py` | Forward pass unchanged |
| `training/freeze.py` | Freeze logic unchanged |
| `models/crosstransformer3d.py` | Model architecture unchanged |
| Any parquet files | Auto-scaled at runtime |

---

## 7. Training Configuration

### 7.1 Parameters

| Parameter | Value | Rationale |
|---|---|---|
| **Data** | | |
| num UUIDs | 8,299 | All available data |
| clip_length | 8 | Match original TrajectoryCrafter training, fits in memory |
| output_size | 384 × 672 | Match original, standard for CogVideoX |
| geometry_size | (not set) | Defaults to output_size; avoids resize branches |
| sampling | per-UUID random window | 8K is large enough; see Section 4.4 |
| shuffle | **True** | Critical fix |
| target cameras | cross_left, cross_right | Alternating by sample index |
| prior_mode | depthcrafter | RGB-only baseline — no LiDAR |
| **Optimization** | | |
| batch_size | 1 per GPU | Safe for memory with 5B model |
| GPUs | 8 | 1 node |
| effective batch | 8 | |
| learning_rate | 1e-4 | Same as existing Stage 1 |
| optimizer | AdamW | Same as existing |
| num_steps | 20,000 | ~19 epochs over 8,299 UUIDs |
| **Trainable** | | |
| trainable params | ref_patch_embed + perceiver_cross_attention | Minimal, safe |
| frozen params | VAE, T5, main transformer, DepthCrafter | Everything else |
| **Monitoring** | | |
| save_every | 1,000 | 20 checkpoints total |
| preview_every | 200 | Visual quality tracking |
| num_workers | 4 | Video decoding bottleneck |

### 7.2 Training Schedule

```
8,299 UUIDs / 8 GPUs / bs=1 = 1,037 steps per epoch

Step       Epoch   Expected behavior
──────     ─────   ─────────────────────────────────
0-1K       ~1      First full pass, loss should drop fast
1K-5K      ~5      Loss stabilizing, check previews at step 1K/2K/3K
5K-10K     ~10     Quality should be visibly improving in previews
10K-20K    ~19     Diminishing returns, look for convergence plateau
```

### 7.3 Resolution Config: Why geometry_size = output_size

When `--geometry-height` and `--geometry-width` are **not passed**, the dataset logic falls back:

```python
# dataset_rig_stage1.py:45-46
def _geometry_size(self):
    return self.config.geometry_size or self.config.output_size
    # geometry_size=None → returns output_size=(384,672)
```

Since geometry_size == output_size, all resize branches are skipped:

```python
# dataset_rig_stage1.py:111-112
if geometry_size == self.config.output_size:
    source_frames_geometry = source_frames  # no duplicate read

# dataset_rig_stage1.py:134-149
if geometry_size != self.config.output_size:
    # resize warp/depth → SKIPPED
```

This reduces I/O and compute per sample.

---

## 8. End-to-End Data Flow (Train Time)

```
                 Offline (disk)                         Online (per training step)
                 ──────────────                         ──────────────────────────

parquet files ──────→ _raw_camera_intrinsics() ──→ _scaled_intrinsics(384×672) ─┐
(original res)                                                                   │
                                                                                │
parquet files ──────→ _sensor_to_vehicle()                                      │
(physical, no scale)      │                                                     │
                          ├── source_to_vehicle (4×4)                           │
                          └── target_to_vehicle (4×4)                           │
                                │                                               │
                                v                                               │
                     target_from_source = inv(T_tgt) @ T_src                   │
                                │                                               │
                                │     DepthCrafter cache ──→ depth[start:+8]   │
                                │     (384×672, fp16→fp32)       │              │
                                │                                │              │
                                v                                v              v
source.mp4 ──→ read_video_clip(384×672) ──→ build_warp_and_mask(K, E, depth)
                    │                              │
                    │                        warp_render (384×672)
                    │                        warp_mask   (384×672)
                    │                              │
target.mp4 ──→ read_video_clip(384×672)            │
                    │                              │
                    v                              v
             ┌──────────────────────────────────────────────┐
             │  CogVideoX Diffusion Model (384×672)         │
             │  VAE encode → latent space                   │
             │  Noise prediction → MSE loss                 │
             └──────────────────────────────────────────────┘
```

---

## 9. Execution Phases

### Phase 0: Code Changes (10 minutes)

| # | File | Change | Lines |
|---|---|---|---|
| 0a | `training/depthcrafter_cache.py` | `.float()` → `.half()` in save path | 1 line |
| 0b | `training/train_stage1.py` | `shuffle=False` → `shuffle=True` in DataLoader/sampler | 2 lines |
| 0c | Verify | Run smoke test with existing 135-UUID cache at 576×1024 to confirm training loop works | — |

### Phase 1: DepthCrafter Cache Build (1-2 days wall clock)

| # | Task | Validation |
|---|---|---|
| 1a | Single-UUID smoke test at 384×672 + fp16 | Confirm shape=[605,1,384,672], dtype=float16 |
| 1b | Parallel build for 8,299 UUIDs (16-32 GPUs) | Monitor progress; script skips existing |
| 1c | Spot-check | Random sample 5 cache files, verify shape/dtype/content range |

### Phase 2: Training (1-3 days wall clock)

| # | Task | Validation |
|---|---|---|
| 2a | Smoke test with new 384×672 cache (2 steps, 2 UUIDs) | Confirm forward/backward pass succeeds |
| 2b | Full training: 8 GPUs, 20K steps | Monitor loss curve + previews |
| 2c | Checkpoints | 20 saved (every 1K steps), previews every 200 steps |

### Phase 3: Evaluation

| # | Task |
|---|---|
| 3a | Inference on held-out front_wide clips |
| 3b | Compare cross_left / cross_right predictions vs GT |
| 3c | If LiDAR-prior results exist, compare to assess depth quality gap |

---

## 10. Commands Reference

### Smoke Test (Phase 0c / 2a)

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=1 \
  -m training.train_stage1 \
  --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/posttrain_symlink_bundle_b0/fullseq_h_576_w_1024/by_uuid \
  --prior-mode depthcrafter \
  --depthcrafter-cache-root /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/posttrain_symlink_bundle_b0/fullseq_h_576_w_1024/depthcrafter_cache/fullseq_h_576_w_1024 \
  --uuid-allowlist-json /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/posttrain_symlink_bundle_b0/fullseq_h_576_w_1024/intersection_uuids.json \
  --clip-length 8 --height 384 --width 672 \
  --geometry-height 576 --geometry-width 1024 \
  --batch-size 1 --num-steps 2 --save-every 1 --preview-every 1 \
  --max-items 2
```

### Full Training (Phase 2b)

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 \
  -m training.train_stage1 \
  --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid \
  --prior-mode depthcrafter \
  --depthcrafter-cache-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/depthcrafter_cache_384x672 \
  --clip-length 8 --height 384 --width 672 \
  --batch-size 1 --num-steps 20000 --learning-rate 1e-4 \
  --save-every 1000 --preview-every 200 \
  --num-workers 4
```

Note: `--geometry-height` and `--geometry-width` are **intentionally omitted** so geometry_size defaults to output_size (384×672). This avoids an extra resize pass.

### Inference (Phase 3a)

```bash
python inference.py \
  --video_path /path/to/test_front_wide.mp4 \
  --camera target --target_pose 0 -30 0.2 0 0 \
  --transformer_path /path/to/best_checkpoint \
  --video_length 49 --diffusion_inference_steps 50
```

---

## 11. Key File Index

For any agent working on this experiment, here are the files you need to know:

### Files You Will Modify

| File | Purpose |
|---|---|
| `training/depthcrafter_cache.py` | Change save precision to fp16 |
| `training/train_stage1.py` | Fix shuffle, launch training |

### Files You Will Read (but not modify)

| File | Purpose |
|---|---|
| `training/dataset_rig_stage1.py` | Dataset class — per-UUID random window sampling, depth loading, warp computation |
| `training/geometry_rig.py` | Intrinsics scaling, extrinsics loading, depth→warp projection |
| `training/forward_stage1.py` | Forward pass: `load_stage1_components()`, `compute_stage1_loss()` |
| `training/rig_parquet.py` | Metadata discovery: `discover_uuid_dirs()`, `build_stage1_metadata()` |
| `training/config.py` | `Stage1RigDataConfig` — clip_length, output_size, geometry_size, prior_mode |
| `training/freeze.py` | What gets frozen vs trainable |
| `training/collate.py` | Batch collation for DataLoader |
| `training/distributed.py` | DDP utilities |
| `training/validate_stage1.py` | Preview generation |
| `models/crosstransformer3d.py` | CrossTransformer3DModel — ref_patch_embed + perceiver_cross_attention |
| `training/build_depthcrafter_cache.py` | Cache builder entry point |

### Files That Are Irrelevant to This Experiment

| File/Directory | Why |
|---|---|
| `training/dualmemory_model.py` | Dual-memory architecture — not used in B0 baseline |
| `training/geometry_memory.py` | Dual-memory component |
| `training/appearance_memory.py` | Dual-memory component |
| `training/pose_conditioning.py` | Dual-memory component |
| `training/depth_branch_dualmemory.py` | Dual-memory component |
| `training/*frontwide_dualmemory*` | Frontwide dual-memory variant — not used |
| `training/build_lidar_depth_cache.py` | LiDAR cache — not used in RGB-only baseline |
| `training/lidar_depth_cache.py` | LiDAR cache loading — not used |

---

## 12. What This Baseline Will Tell Us

| Question | If Yes | If No |
|---|---|---|
| Can vanilla TrajectoryCrafter learn rig NVS with DepthCrafter prior? | Monocular depth is sufficient → expand to more cameras | Depth quality is the bottleneck → finetune DepthCrafter first (Step A in roadmap) |
| How much does depth quality matter? | Small gap vs LiDAR → invest in generator | Large gap vs LiDAR → invest in depth |
| Is 8K UUIDs enough data? | Proceed with current dataset | Need more data or augmentation |
| Is 20K steps sufficient? | If plateau before 10K → can iterate faster. If still dropping at 20K → extend | — |

---

## 13. Constraints and Non-Goals

### This experiment does NOT:

- Use LiDAR in the forward pass (it's an RGB-only baseline)
- Train the VAE, T5, or main transformer backbone
- Use dual-memory architecture
- Use view-graph consistency losses
- Generate rear cameras (only cross_left and cross_right)
- Require any changes to parquet calibration files
- Require new dataset classes

### Assumptions:

- DepthCrafter produces usable monocular depth at 384×672 for driving scenes
- 8 frames per clip is sufficient temporal context (matches original TrajectoryCrafter)
- cross_left and cross_right have enough geometric relationship with front_wide for warp-based conditioning to help
- The existing warp logic (`build_warp_and_mask`) handles the front_wide → cross_{left,right} geometry correctly

---

## 14. Glossary

| Term | Meaning |
|---|---|
| **UUID** | A unique driving sequence (~20 seconds, ~605 frames at 30fps) |
| **front_wide** | The forward-facing wide-angle camera — our source view |
| **cross_left / cross_right** | Side-facing cameras — our target views for this baseline |
| **DepthCrafter** | Monocular depth estimation model (frozen, used as prior only) |
| **warp_render** | Source view pixels projected into the target camera's image plane using depth + calibration |
| **warp_mask** | Binary mask indicating which target pixels have valid warped content |
| **inpaint_latents** | VAE-encoded warp_render concatenated with mask — tells the model "here's a rough version, fill in the rest" |
| **cross_latents** | VAE-encoded source frames — gives the model reference appearance information |
| **perceiver_cross_attention** | The cross-conditioning mechanism that attends from target latents to source reference latents |
| **geometry_size** | Resolution at which depth/warp are computed; in this experiment = output_size = 384×672 |
| **prior_mode** | Which depth source to use: `depthcrafter`, `lidar`, or `mixed` — we use `depthcrafter` |
