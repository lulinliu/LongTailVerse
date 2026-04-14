# Baseline RGB-Only: TrajectoryCrafter Finetune with DepthCrafter Prior

## 1. Goal

Use the **original TrajectoryCrafter Stage 1 pipeline** (not dual-memory, not world-graph) to finetune on our driving rig data, using **only RGB + DepthCrafter** as the geometry prior. No LiDAR in the forward pass.

This is the simplest possible baseline to answer:

> Can the vanilla TrajectoryCrafter cross-attention modules learn front_wide -> cross_left/right generation when trained on our data with a monocular depth prior?

---

## 2. What We Have

### Data

| Item | Value |
|---|---|
| Data root | `/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid` |
| Total UUIDs | **8,299** |
| Allowlist (quality-filtered) | 18,808 (superset from larger pool) |
| Frames per UUID | ~605 (30 fps, ~20 seconds) |
| Resolution (raw) | 1920 x 1080 |
| Camera views available | front_wide, cross_left, cross_right, front_tele, rear_left, rear_right, rear_tele (all undistorted) |
| Calibration | intrinsics + extrinsics per UUID (parquet, simplecalib) |
| LiDAR | available but **not used in forward pass** for this baseline |

### Existing Caches (partial)

| Cache | Location | Count | Shape |
|---|---|---|---|
| DepthCrafter | `posttrain_symlink_bundle_b0/.../depthcrafter_cache` | 135 UUIDs | `[605, 1, 576, 1024]` per UUID |
| LiDAR | `posttrain_symlink_bundle_b0/.../lidar_cache` | 135 UUIDs | same |

**Action required**: batch-compute DepthCrafter cache for all 8,299 UUIDs (see Section 5.1).

### Model

| Component | Path |
|---|---|
| CogVideoX-Fun base | `checkpoints/CogVideoX-Fun-V1.1-5b-InP` |
| TrajectoryCrafter weights | `checkpoints/TrajectoryCrafter` |
| DepthCrafter | `checkpoints/DepthCrafter` + `checkpoints/stable-video-diffusion-img2vid` |

### What We Train

Only the cross-conditioning modules in `CrossTransformer3DModel`:

```
ref_patch_embed            — reference video patch embedding
perceiver_cross_attention  — 15 perceiver blocks (one every 2 transformer layers)
```

Everything else frozen: VAE, T5, main transformer backbone, DepthCrafter.

---

## 3. Pipeline: What Happens Per Training Step

```
source video (front_wide)          target video (cross_left or cross_right)
       |                                      |
       v                                      v
  DepthCrafter depth (cached)           target frames (GT supervision)
       |                                      |
       v                                      |
  warp source->target                         |
  (depth + extrinsics)                        |
       |                                      |
       v                                      |
  warp_render + warp_mask                     |
       |                                      |
       |   source_frames (reference)          |
       |        |                             |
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

---

## 4. Sampling Strategy Analysis

### The Core Problem

Each UUID has ~605 frames. Training clip_length = 8 frames. With **8,299 UUIDs**, the question is how to sample clips.

### Option A: Per-UUID Random Window (Current Stage 1)

```python
__len__ = num_uuids                    # 8,299
__getitem__(idx):
    uuid = uuids[idx]
    start = randint(0, 597)            # random every call
    return frames[start : start + 8]
```

| Metric | Value |
|---|---|
| `__len__` | 8,299 |
| One epoch (8 GPUs, bs=1) | ~1,037 steps |
| 10K steps | ~9.6 epochs, each UUID seen ~10 times with different random window |
| 20K steps | ~19 epochs, ~20 different windows per UUID |

| Pro | Con |
|---|---|
| **Already implemented**, zero code change | No shuffle in current code (must fix) |
| `__len__` = 8,299, reasonable epoch size | Each UUID only 1 window per epoch |
| Cross-epoch variation (different random start each time) | With 8 GPUs, epoch = 1,037 steps — might feel small |

### Option B: Strided Sliding Window

```python
__init__:
    for each uuid:
        for start in range(0, 605 - clip_length, stride):
            windows.append((uuid_idx, start))

__len__ = total_windows
__getitem__(idx):
    uuid_idx, start = windows[idx]
    return frames[start : start + 8]
```

| Stride | Windows/UUID | Total `__len__` | One epoch (8 GPUs) |
|---|---|---|---|
| 4 | 150 | **1,244,850** | 155,606 steps — far too long |
| 8 | 75 | 622,425 | 77,803 steps — still too long |
| 16 | 38 | 315,362 | 39,420 steps — one epoch is the entire training |
| 32 | 19 | 157,681 | 19,710 steps — barely manageable |

| Pro | Con |
|---|---|
| Exhaustive coverage | **Massive `__len__`**, one epoch takes entire training budget |
| No window wasted | Adjacent windows 87.5% overlapping (stride=4) |
| | Never finishes a full epoch → most windows never seen |

### Option C: Pre-Segmented (wan_va style)

| Pro | Con |
|---|---|
| Full control over segment distribution | Extra offline step |
| Can skip boring segments | No cross-epoch variation |

Not needed — TrajectoryCrafter does VAE encoding online, no reason to lock down segments.

### Option D: Per-UUID Multi-Window (Hybrid)

```python
__len__ = num_uuids * K                # 8,299 * 4 = 33,196
__getitem__(idx):
    uuid_idx = idx // K
    start = randint(0, 597)            # random each call
    return frames[start : start + 8]
```

| Pro | Con |
|---|---|
| Increases effective epoch size | `K` is a magic number |
| Maintains cross-epoch variation | Diminishing returns vs just running more epochs |

---

### Recommendation: Option A with shuffle=True

**With 8,299 UUIDs, the original per-UUID random window is the right design.** The original code was built for 18K UUIDs — 8K is the same regime.

The key math:

```
8,299 UUIDs × 1 random window per epoch
= 8,299 clips per epoch

At 8 GPUs, bs=1:
  1 epoch = 1,037 steps
  20K steps = 19 epochs
  → each UUID seen ~19 times, each time a different random 8-frame window
  → covers 19/597 = 3.2% of each UUID's possible windows per training run

This is normal for diffusion training on large datasets.
The model never needs to see every possible window — it needs variety.
```

**Why NOT sliding window for 8K UUIDs**:

- stride=4 gives 1.2M windows — one epoch would take the entire 20K-step training budget
- Most windows never get seen anyway, so the "exhaustive" benefit is illusory
- Adjacent windows share 7/8 frames — wasted compute
- Adds code complexity for no gain at this scale

**The one fix needed**: change `shuffle=False` to `shuffle=True` in the DataLoader. Without shuffle, consecutive batches hit consecutive UUIDs, which might have correlated content (alphabetical UUID order). With shuffle, every batch is a random UUID with a random window — perfect i.i.d. sampling for diffusion training.

---

## 5. Implementation Plan

### 5.1 Batch-Compute DepthCrafter Cache (all 8,299 UUIDs)

**Estimated cost**: ~346 GPU-hours total.

| GPUs | Wall time |
|---|---|
| 8 | ~43 hours (1.8 days) |
| 16 | ~22 hours (0.9 days) |
| 32 | ~11 hours |

```bash
# Can parallelize by splitting UUIDs across jobs
python -m training.build_depthcrafter_cache \
  --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid \
  --cache-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/depthcrafter_cache \
  --height 576 --width 1024 \
  --depth-inference-steps 5
```

Output per UUID: `{uuid}/front_depth.pt` containing `{depth_sequence: [605, 1, 576, 1024]}`.

**Phased approach** (train while caching):
- Phase 0: smoke test on 135 existing cached UUIDs
- Phase 1: start training on 135 while cache job runs for the rest
- Phase 2: once cache is complete, restart training on all 8,299

### 5.2 Fix shuffle in train_stage1.py

Minimal change:

```python
# In train_stage1.py, line 133-140
sampler = DistributedSampler(dataset, shuffle=True) if dist_state.enabled else None
dataloader = DataLoader(
    dataset,
    batch_size=args.batch_size,
    shuffle=(sampler is None),    # True when no DDP, False when DDP (sampler handles it)
    num_workers=args.num_workers,
    collate_fn=stage1_rig_collate,
    sampler=sampler,
)
```

### 5.3 Smoke Test (135 UUIDs)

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

### 5.4 Full Training (8,299 UUIDs)

```bash
torchrun --standalone --nnodes=1 --nproc_per_node=8 \
  -m training.train_stage1 \
  --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid \
  --prior-mode depthcrafter \
  --depthcrafter-cache-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/depthcrafter_cache \
  --clip-length 8 --height 384 --width 672 \
  --geometry-height 576 --geometry-width 1024 \
  --batch-size 1 --num-steps 20000 --learning-rate 1e-4 \
  --save-every 1000 --preview-every 200 \
  --num-workers 4
```

### 5.5 Inference Verification

```bash
python inference.py \
  --video_path /path/to/test_front_wide.mp4 \
  --camera target --target_pose 0 -30 0.2 0 0 \
  --transformer_path /path/to/best_checkpoint \
  --video_length 49 --diffusion_inference_steps 50
```

---

## 6. Training Parameters

| Parameter | Value | Rationale |
|---|---|---|
| **Data** | | |
| num UUIDs | 8,299 | All available data |
| clip_length | 8 | Match original training, fits in memory |
| output_size | 384 x 672 | Match original, standard for CogVideoX |
| geometry_size | 576 x 1024 | Match DepthCrafter cache resolution |
| sampling | per-UUID random window | 8K UUIDs is large enough, no sliding window needed |
| shuffle | **True** | Must fix from current False |
| target cameras | cross_left, cross_right | Alternating by sample index |
| prior_mode | depthcrafter | RGB-only baseline |
| **Optimization** | | |
| batch_size | 1 per GPU | Safe for memory with 5B model |
| GPUs | 8 | 1 node |
| global_batch | 8 | |
| learning_rate | 1e-4 | Same as existing Stage 1 |
| optimizer | AdamW | Same as existing |
| num_steps | 20,000 | ~19 epochs over 8,299 UUIDs |
| **Training scope** | | |
| trainable | ref_patch_embed + perceiver_cross_attention | Minimal, safe |
| frozen | VAE, T5, main transformer, DepthCrafter | Everything else |
| **Monitoring** | | |
| save_every | 1,000 | 20 checkpoints total |
| preview_every | 200 | Visual quality tracking |
| num_workers | 4 | Video decoding bottleneck |

### Training Schedule Breakdown

```
8,299 UUIDs / 8 GPUs / bs=1 = 1,037 steps per epoch

Step      Epoch   What happens
──────    ─────   ───────────────────────────────────
0-1K      ~1      First full pass, loss should drop fast
1K-5K     ~5      Loss stabilizing, check previews
5K-10K    ~10     Quality should be visibly improving
10K-20K   ~19     Diminishing returns, look for convergence
```

---

## 7. What This Baseline Will Tell Us

1. **Can vanilla TrajectoryCrafter learn rig NVS with DepthCrafter prior?**
   - Yes → monocular depth is sufficient, proceed to expand cameras
   - No → depth quality is the bottleneck, need DepthCrafter finetune first

2. **How much does depth quality matter?**
   - Compare with LiDAR-prior runs if available
   - Large gap → invest in depth; small gap → invest in generator

3. **Is 8K UUIDs enough?**
   - Should be more than enough — original paper trained on comparable scale

4. **Data efficiency: 20K steps sufficient?**
   - If loss still dropping at 20K → extend
   - If plateau before 10K → 20K is overkill, can iterate faster

---

## 8. Relationship to Existing Roadmap

This baseline = **B0 depthcrafter-only** from the [monocular 5-view roadmap](monocular_5view_training_roadmap.md):

```
  ┌──────────────────────┐
  │  Baseline RGB-Only   │  ◄── this doc
  │  (B0, DC prior only) │
  └──────────┬───────────┘
             │
             v
  ┌──────────────────────┐
  │  A: Finetune         │
  │  DepthCrafter        │
  └──────────┬───────────┘
             │
             v
  ┌──────────────────────┐
  │  B1: Generator +     │
  │  improved DC prior   │
  └──────────┬───────────┘
             │
             v
  ┌──────────────────────┐
  │  B2: Final alignment │
  │  (optional)          │
  └──────────────────────┘
```

---

## 9. Files To Modify

| File | Change | Scope |
|---|---|---|
| `training/train_stage1.py` | Fix `shuffle=False` → `True` for both DDP sampler and non-DDP DataLoader | 2 lines |
| (nothing else) | All other code is reused as-is | |

**No new dataset class needed.** With 8,299 UUIDs, the existing `Stage1RigDataset` with its per-UUID random window is the correct design. The only bug is `shuffle=False`.

The main work is **data preparation** (DepthCrafter cache for all 8,299 UUIDs), not code changes.
