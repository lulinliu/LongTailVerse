# Dual-Memory Fine-Tuning Pipeline

## 1. Goal

Generate `front_left` / `front_right` camera videos from a single `front_wide` source
video under a fixed multi-camera driving rig.

Core idea: decouple the source information into two memory streams —
**Geometry Memory** (3D structure) and **Appearance Memory** (texture/color) —
so the target model can query different levels of information separately.

---

## 2. System Overview

```
  ┌──────────────────────────── Multi-Camera Rig Recording ─────────────────────────────┐
  │                                                                                      │
  │     front_wide (source)          front_left / front_right (target)        LiDAR      │
  │            │                                │                               │        │
  └────────────┼────────────────────────────────┼───────────────────────────────┼────────┘
               │                                │                               │
               v                                v                               v
  ┌─────────────────────┐          ┌──────────────────────┐         ┌────────────────────┐
  │  Source Frames       │          │  Target Frames (GT)  │         │  LiDAR Depth (GT)  │
  │  64 frames @ stride 2│          │  16 frames @ stride 2│         │  supervision only  │
  │  full-res + geo-res  │          │  full-res only       │         │  not in forward     │
  └─────────┬───────────┘          └──────────┬───────────┘         └──────────┬─────────┘
            │                                 │                                │
            v                                 v                                v
  ┌──────────────────────────────────────────────────────────────────────────────────────┐
  │                               Forward + Loss (see below)                             │
  └──────────────────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Data Sampling

Each training sample comes from one UUID recording (~600 frames per camera).

```
  Source (front_wide) timeline:
  ──────────────────────────────────────────────────────────────────────────
  |<================ memory window: 64 frames, stride 2 ================>|
  |           covers a span of 127 × stride = ~128 raw frames            |
  |                                                                       |
  0   2   4   6  ...                                      ...  124  126   frame indices
  o   o   o   o  ...  o   o   o   o   o   o   o   o  ...  o    o    o
                      |<-- target clip: 16 frames, stride 2 -->|
                       centered inside the memory window

  Target (front_left or front_right):
  ──────────────────────────────────────────────────────────────────────────
  16 frames, each timestamp-aligned to the corresponding source frame
  via argmin(|target_ts − source_ts|)
```

**Key numbers (default config):**

| Parameter           | Value     | Meaning                                       |
|---------------------|-----------|-----------------------------------------------|
| `memory_length`     | 64        | # source frames loaded                        |
| `memory_stride`     | 2         | sample every 2nd raw frame                    |
| `target_clip_length`| 16        | # target frames to predict                    |
| `target_stride`     | 2         | target sampling stride within memory window   |
| `output_size`       | 384 × 672 | full resolution (appearance + target gen)      |
| `geometry_output_size`| 128 × 192 | low resolution (depth branch + geometry mem) |

---

## 4. Batch Contents (after collation)

| Key                       | Shape                     | Description                                |
|---------------------------|---------------------------|--------------------------------------------|
| `source_frames`           | (B, 64, 3, 384, 672)     | source RGB at full resolution              |
| `source_frames_geometry`  | (B, 64, 3, 128, 192)     | source RGB at geometry resolution          |
| `target_frames`           | (B, 16, 3, 384, 672)     | target RGB ground truth                    |
| `source_depth_gt`         | (B, 64, 1, 128, 192)     | LiDAR-rendered source depth GT             |
| `target_depth_gt`         | (B, 16, 1, 128, 192)     | LiDAR-rendered target depth GT             |
| `target_pose_embedding`   | (B, 25)                   | flattened relative extrinsics + intrinsics |
| `target_memory_positions` | (B, 16)                   | which source indices the 16 targets map to |

---

## 5. Forward Pass — Full Pipeline

```
  source_frames_geometry                 source_frames              Camera Params
  (B, 64, 3, 128, 192)                  (B, 64, 3, 384, 672)      (extr 4×4 + intr 3×3)
         │                                      │                         │
         ▼                                      │                         ▼
  ╔══════════════════════╗                      │               ╔═════════════════════╗
  ║  ① Depth Branch      ║                      │               ║  ④ Pose Embedding   ║
  ║  (DepthCrafter)      ║                      │               ║                     ║
  ║                      ║                      │               ║  flatten(extr) = 16d║
  ║  image_encoder       ║                      │               ║  flatten(intr) =  9d║
  ║       ↓              ║                      │               ║  cat → 25d          ║
  ║  VAE encode          ║                      │               ╚══════════╤══════════╝
  ║       ↓              ║                      │                          │
  ║  UNet denoise        ║                      │                          │
  ║       ↓              ║                      │                  pose_embedding
  ║  VAE decode          ║                      │                  (B, 25)
  ║       ↓              ║                      │                          │
  ║  normalize to depth  ║                      │                          │
  ╚══════════╤═══════════╝                      │                          │
             │                                  │                          │
       pred_depth                               │                          │
   (B, 64, 1, 128, 192)                        │                          │
             │                                  │                          │
       ┌─────┴──────────┐                      │                          │
       │                │                      │                          │
       ▼                ▼                      ▼                          │
  ╔══════════════════════════╗   ╔════════════════════════════╗            │
  ║  ② Geometry Memory       ║   ║  ③ Appearance Memory       ║            │
  ║                          ║   ║                            ║            │
  ║  INPUT:                  ║   ║  INPUT:                    ║            │
  ║   src_geo (B,64,3,128,192)║   ║   src_full (B,64,3,384,672)║            │
  ║   pred_depth (B,64,1,...)║   ║                            ║            │
  ║                          ║   ║  OPERATION:                ║            │
  ║  OPERATION:              ║   ║   flatten spatial dims     ║            │
  ║   cat(RGB, depth) → 4ch  ║   ║   permute to token format ║            │
  ║   flatten spatial dims   ║   ║                            ║            │
  ║   permute to token format║   ║  OUTPUT:                   ║            │
  ║                          ║   ║   (B, 64, 258048, 3)      ║            │
  ║  OUTPUT:                 ║   ║    ═ (B, 64, 384×672, 3)  ║            │
  ║   geometry_tokens        ║   ╚═════════════╤══════════════╝            │
  ║   (B, 64, 24576, 4)     ║                 │                          │
  ║    ═ (B, 64, 128×192, 4)║                 │                          │
  ║                          ║                 │                          │
  ║   target_mask            ║                 │                          │
  ║   (B, 64, 1, 128, 192)  ║                 │                          │
  ║    ═ (pred_depth > 0)    ║                 │                          │
  ╚════════════╤═════════════╝                 │                          │
               │                               │                          │
               │         target_frames         │                          │
               │      (B, 16, 3, 384, 672)     │                          │
               │               │               │                          │
               ▼               ▼               ▼                          ▼
  ╔══════════════════════════════════════════════════════════════════════════════╗
  ║                         ⑤ Target Model (Backbone)                          ║
  ║                                                                            ║
  ║   Inputs:                                                                  ║
  ║     hidden_states    = target_frames        (B, 16, 3, 384, 672)           ║
  ║     geometry_memory  = geometry_tokens      (B, 64, 24576, 4)             ║
  ║     appearance_memory= appearance_tokens    (B, 64, 258048, 3)            ║
  ║     pose_embedding   = pose_embedding       (B, 25)                        ║
  ║                                                                            ║
  ║   Current bootstrap implementation:                                        ║
  ║     video_proj(target_frames)                                              ║
  ║       + mean_pool(geometry_memory) → linear → additive bias                ║
  ║       + mean_pool(appearance_memory) → linear → additive bias              ║
  ║       + pose_embedding → linear → additive bias                            ║
  ║                                                                            ║
  ║   Planned full implementation:                                             ║
  ║     TrajectoryCrafter / CogVideoX-Fun diffusion backbone                  ║
  ║     cross-attend to geometry_memory                                        ║
  ║     cross-attend to appearance_memory                                      ║
  ╚══════════════════════════════╤═══════════════════════════════════════════════╝
                                │
                                ▼
                     target_prediction
                    (B, 16, 3, 384, 672)
```

---

## 6. Loss Computation

```
                    target_prediction              pred_depth                target_mask
                  (B, 16, 3, 384, 672)        (B, 64, 1, 128, 192)     (B, 64, 1, 128, 192)
                          │                           │                        │
                          │                           │              gather by target_memory_positions
                          │                           │                        │
                          │                           │                        ▼
                          │                           │               (B, 16, 1, 128, 192)
                          │                           │                        │
                          ▼                           ▼                        ▼
                  ┌───────────────┐          ┌─────────────────┐      ┌─────────────────┐
                  │   L_diff      │          │  L_depth_src    │      │   L_geo_tgt     │
                  │   (MSE)       │          │  (L1)           │      │   (L1)          │
                  │               │          │                 │      │                 │
                  │  prediction   │          │  pred_depth     │      │  target_mask    │
                  │     vs        │          │     vs          │      │     vs          │
                  │  target_frames│          │  source_depth_gt│      │ (target_depth   │
                  │  (GT RGB)     │          │  (LiDAR GT)     │      │  _gt > 0)       │
                  └───────┬───────┘          └────────┬────────┘      └────────┬────────┘
                          │                           │                        │
                          │          Main objective   │  Depth supervision     │  Geometry
                          │          for generation   │  for depth branch      │  consistency
                          │                           │                        │
                          └───────────────────────────┴────────────────────────┘
                                                      │
                                                      ▼
                                    total_loss = L_diff + L_depth_src + L_geo_tgt
                                                  (equal weight 1:1:1)
```

**Loss semantics:**

| Loss         | Type | What it supervises                | Ground truth source     |
|--------------|------|-----------------------------------|-------------------------|
| `L_diff`     | MSE  | Target video generation quality   | Target camera RGB video |
| `L_depth_src`| L1   | Depth prediction accuracy         | Source LiDAR rendering  |
| `L_geo_tgt`  | L1   | Depth validity mask consistency   | Target LiDAR rendering  |

---

## 7. Dual Resolution Design

The pipeline operates at two resolutions to balance compute and quality:

```
  ┌──────────────────────────────────────────────────────────────┐
  │  Full Resolution Path  (384 × 672)                          │
  │                                                              │
  │  source_frames ──────────→ Appearance Memory                │
  │  target_frames ──────────→ Target Model input + GT          │
  │  target_prediction ──────→ Output                           │
  ├──────────────────────────────────────────────────────────────┤
  │  Geometry Resolution Path  (128 × 192)                      │
  │                                                              │
  │  source_frames_geometry ─→ Depth Branch input               │
  │  pred_depth ─────────────→ Geometry Memory                  │
  │  source_depth_gt ────────→ L_depth_src supervision          │
  │  target_depth_gt ────────→ L_geo_tgt supervision            │
  └──────────────────────────────────────────────────────────────┘
```

Why two resolutions:
- Depth prediction and geometric reasoning don't need full resolution → saves significant GPU memory
- Appearance and final generation need full resolution → preserves texture detail

---

## 8. Pose Conditioning

The pose embedding encodes the spatial relationship between source and target cameras:

```
  source camera (front_wide)             target camera (front_left / front_right)
         │                                        │
         ▼                                        ▼
  source_to_vehicle (4×4)               target_to_vehicle (4×4)
         │                                        │
         └──────────────┬─────────────────────────┘
                        │
                        ▼
          relative_extrinsics = inv(target_to_vehicle) @ source_to_vehicle
                  (4 × 4 matrix)
                        │
                        ▼
             flatten → 16 dimensions
                        │
                        ├─── cat ──── flatten(target intrinsics 3×3) → 9 dimensions
                        │
                        ▼
               pose_embedding (25 dimensions)
```

This is a **fixed** transform per camera pair under the rigid rig — it does not change
frame-to-frame within a clip. It encodes "where is the target camera relative to the source."

---

## 9. Geometry Memory — Detail

```
  source_frames_geometry          pred_depth
  (B, 64, 3, 128, 192)        (B, 64, 1, 128, 192)
         │                           │
         └────── cat on dim=2 ───────┘
                     │
                     ▼
            (B, 64, 4, 128, 192)       ← 4 channels: R, G, B, Depth
                     │
              flatten(dim=3)           ← merge H×W into one spatial dim
                     │
                     ▼
            (B, 64, 4, 24576)          ← 24576 = 128 × 192
                     │
           permute(0, 1, 3, 2)         ← to (batch, time, spatial, channels)
                     │
                     ▼
        geometry_tokens (B, 64, 24576, 4)

  Each token = one pixel's (R, G, B, predicted_depth).
  64 frames of 24576 tokens each → the model sees the full source scene
  at geometry resolution with per-pixel depth.

  Side output:
    target_mask = (pred_depth > 0)  →  (B, 64, 1, 128, 192)
    Used in L_geo_tgt loss only (gathered to 16 target frames via target_memory_positions).
```

---

## 10. Appearance Memory — Detail

```
  source_frames
  (B, 64, 3, 384, 672)
         │
  flatten(dim=3)                ← merge H×W
         │
         ▼
  (B, 64, 3, 258048)           ← 258048 = 384 × 672
         │
  permute(0, 1, 3, 2)          ← to (batch, time, spatial, channels)
         │
         ▼
  appearance_tokens (B, 64, 258048, 3)

  Each token = one pixel's (R, G, B) at full resolution.
  Preserves fine-grained texture, color, and appearance cues
  that the geometry path (at 128×192) would lose.
```

---

## 11. Training Configuration

| Item                  | Value                                |
|-----------------------|--------------------------------------|
| Optimizer             | AdamW, lr = 1e-3                     |
| Batch size (per GPU)  | 1                                    |
| Distributed           | DDP + NCCL (multi-node multi-GPU)    |
| Depth backbone init   | DepthCrafter (jointly fine-tuned)    |
| Target backbone       | Bootstrap placeholder (to be replaced with CogVideoX-Fun) |
| Checkpoint format     | `{model_state, optimizer_state, step}` via `torch.save` |
| Logging               | JSONL per-step records               |
| Data                  | 135 UUID samples, ~600 frames each   |

---

## 12. End-to-End Data Flow Summary

```
  ┌─────────┐     ┌──────────────┐     ┌───────────────────┐     ┌─────────────────┐
  │  Rig    │────→│  Dataset      │────→│  Collate          │────→│  Forward Pass   │
  │  Data   │     │  per-sample   │     │  batch tensors    │     │                 │
  └─────────┘     └──────────────┘     └───────────────────┘     └────────┬────────┘
                                                                          │
       ┌──────────────────────────────────────────────────────────────────┘
       │
       ▼
  source_frames_geometry ──→ Depth Branch ──→ pred_depth ──┬──→ Geometry Memory ──┐
                                                           │                      │
  source_frames ───────────────────────────→ Appearance Memory ──┐                │
                                                                 │                │
  camera params ───────────────────────────→ Pose Embedding ──┐  │                │
                                                              │  │                │
  target_frames ──────────────────────────────────────────────┼──┼──┐             │
                                                              │  │  │             │
                                                              ▼  ▼  ▼             │
                                                         Target Model ←───────────┘
                                                              │
                                                              ▼
                                                     target_prediction
                                                              │
                            ┌─────────────────────────────────┼─────────────────┐
                            ▼                                 ▼                 ▼
                        L_diff (MSE)                   L_depth_src (L1)   L_geo_tgt (L1)
                    prediction vs GT               pred_depth vs LiDAR   mask vs LiDAR
                            │                                 │                 │
                            └────────────── + ────────────────┴─────────────────┘
                                            │
                                       total_loss
                                            │
                                       backward()
```
