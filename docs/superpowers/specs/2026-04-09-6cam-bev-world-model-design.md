# Design Spec: 6-Camera BEV World Model with Shared Decoder

> **Status**: Active
> **Author**: Lulin
> **Date**: 2026-04-09
> **Decision log**: [../decision_log.md](../../decision_log.md) (Decisions 001-007)
> **Prior art**: [6cam_rig_finetune_notes.md](../../6cam_rig_finetune_notes.md) (original converged plan)

---

## 0. How to Read This Document

This is the authoritative design spec for the 6-camera BEV world model. Any agent working on this project should read this document end-to-end before writing code.

**Conventions**:
- `[NEW]` = must be implemented from scratch
- `[MODIFY]` = existing code, needs changes
- `[REUSE]` = existing code, use as-is
- Tensor shapes use `(B, T, C, H, W)` convention (batch, time, channels, height, width)
- All decisions reference the decision log for rationale and alternatives

---

## 1. Goal

Build a **shared-world-state multiview video generation model** for a fixed 6-camera driving rig.

**Training-time inputs**: 6 synchronized camera videos + 360-degree LiDAR + camera calibration

**Training-time outputs**: 5 target camera videos generated from a unified BEV world state

**Inference-time inputs** (future, not this phase): front camera video + estimated pose + monocular depth

**Core hypothesis**: A BEV latent grid, constructed from all cameras + LiDAR via LSS, can serve as a shared world state from which a single decoder generates all 5 target views simultaneously with geometric consistency.

---

## 2. Camera Rig Definition

6 cameras, fixed relative positions on the vehicle (Decision 001):

| ID | Semantic Name | Sensor Name | FoV | Role |
|----|---------------|-------------|-----|------|
| 0 | front | camera_front_wide_120fov_undistorted | 120 deg | source (observed) |
| 1 | front_left | camera_cross_left_120fov_undistorted | 120 deg | target |
| 2 | front_right | camera_cross_right_120fov_undistorted | 120 deg | target |
| 3 | rear_left | camera_rear_left_70fov_undistorted | 70 deg | target |
| 4 | rear_right | camera_rear_right_70fov_undistorted | 70 deg | target |
| 5 | rear | camera_rear_tele_30fov_undistorted | 30 deg | target |

**View graph** (6 edges for consistency loss):
```
front <---> front_left <---> rear_left <---> rear
front <---> front_right <---> rear_right <---> rear
```

**Data location**: `/scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid/{uuid}/all_views_undistorted_simplecalib/`

Each UUID has:
- `camera/{sensor_name}/{uuid}.{sensor_name}.mp4` (video)
- `camera/{sensor_name}/{uuid}.{sensor_name}.timestamps.parquet` (timestamps)
- `calibration/camera_intrinsics` (parquet: camera_name, fx, fy, cx, cy, width=1920, height=1080)
- `calibration/sensor_extrinsics` (parquet: sensor_name, qx, qy, qz, qw, x, y, z)
- LiDAR at `../../lidar/lidar_top_360fov/{uuid}.lidar_top_360fov.parquet`

Total UUIDs: **8,299** with all 7 cameras + LiDAR available.

---

## 3. Architecture Overview

```
Training-time inputs:
  6 camera video clips (8 frames each, 384x672)
  + LiDAR depth (projected per camera, 384x672)
  + intrinsics / extrinsics

                         ┌──────────────────────────────┐
  6 cam video clips ────>│  Image Backbone [REUSE]       │
  (B, 6, T, 3, H, W)    │  frozen VAE encoder           │
                         │  -> per-cam feature maps      │
                         │  (B, 6, T, C_feat, H/8, W/8) │
                         └──────────────┬───────────────┘
                                        │
                         ┌──────────────v───────────────┐
  LiDAR depth ──────────>│  LSS Encoder [NEW]            │
  (B, 6, T, 1, H, W)    │  lift features to 3D pillars  │
                         │  splat to BEV grid            │
                         │  -> (B, T, C_lss, 200, 200)   │
                         └──────────────┬───────────────┘
                                        │
                         ┌──────────────v───────────────┐
                         │  BEV Backbone [NEW]           │
                         │  lightweight CNN/ResNet       │
                         │  -> (B, T, C_bev, 200, 200)   │
                         │  = shared world state z_t     │
                         └──────────────┬───────────────┘
                                        │
                    ┌───────────────────┼───────────────────┐
                    │                   │                    │
              ┌─────v─────┐     ┌───────v───────┐    ┌──────v──────┐
              │ Frustum    │     │ Frustum        │    │ Frustum     │
              │ Sampler    │     │ Sampler        │    │ Sampler     │
              │ cam 1      │     │ cam 2          │    │ cam 5       │
              │ [NEW]      │     │ [NEW]          │    │ [NEW]       │
              └─────┬─────┘     └───────┬───────┘    └──────┬──────┘
                    │                   │                    │
              ┌─────v───────────────────v────────────────────v──────┐
              │  CrossTransformer3DModel (shared decoder) [MODIFY]  │
              │  batch dim = 5 views                                │
              │  KEY/VALUE = camera-specific BEV tokens              │
              │  QUERY = denoising latents per view                 │
              │  + Cross-View Exchange Layers [NEW] (every 6 blks)  │
              │                                                     │
              │  30 CogVideoXBlocks [REUSE, frozen]                 │
              │  15 PerceiverCrossAttention [REUSE, trainable]      │
              │  5 CrossViewExchange [NEW, trainable]               │
              └──────────────────────┬──────────────────────────────┘
                                     │
                              5 target videos
                              (GT supervision)
```

---

## 4. Module Specifications

### 4.1 Image Backbone `[REUSE]`

**Purpose**: Extract per-camera feature maps from video frames.

**Implementation**: Use the frozen CogVideoX VAE encoder.

**Input**: `(B, 6, T, 3, H, W)` where H=384, W=672
**Output**: `(B, 6, T, C_feat, H/8, W/8)` = `(B, 6, T, 16, 48, 84)`

Each camera is encoded independently. The VAE encoder runs 6 times (or batched as `(B*6, T, 3, H, W)`).

**Trainable**: No (frozen).

**Existing code**: `models/autoencoder_magvit.py` -> `AutoencoderKLCogVideoX.encode()`

---

### 4.2 LSS Encoder `[NEW]`

**Purpose**: Lift 2D camera features to 3D using known depth, then splat to BEV grid.

**BEV Parameters** (Decision 004):
- Range: +/-50m in X and Y (ego coordinates)
- Resolution: 0.5m per cell
- Grid size: 200 x 200
- Feature dim per cell: C_lss = 64

**Input**:
- `cam_features`: `(B, 6, T, C_feat, H/8, W/8)` - from image backbone
- `cam_depths`: `(B, 6, T, 1, H, W)` - LiDAR depth projected per camera
- `cam_intrinsics`: `(B, 6, 3, 3)` - scaled to feature map resolution (H/8, W/8)
- `cam_extrinsics`: `(B, 6, 4, 4)` - sensor_to_vehicle transforms

**Output**: `(B, T, C_lss, 200, 200)` - BEV feature grid per timestep

**Algorithm**:
```
For each camera c in {0..5}:
  For each pixel (u, v) in feature map:
    1. Get depth d from cam_depths (bilinear sample at feature resolution)
    2. Backproject to 3D: P_cam = K_inv @ [u, v, 1] * d
    3. Transform to ego: P_ego = extrinsics[c] @ P_cam
    4. Compute BEV cell: (bx, by) = floor((P_ego.xy + 50) / 0.5)
    5. If (bx, by) in [0, 200):
       Scatter feature[c][u][v] to BEV[bx][by] via pillar pooling

Pillar pooling: for each BEV cell, average all features that land in it.
```

**Key design choices**:
- Depth is **known** (LiDAR projected), not predicted. No depth distribution needed.
- Features are lifted at feature-map resolution (48x84), not full resolution (384x672). This is 64x fewer points per camera.
- Pillar pooling uses **average** (not max) to preserve multi-camera contributions.
- Empty BEV cells (no feature projected) get zero vectors.

**Trainable**: The LSS module itself has no learnable parameters in the basic version (pure geometry). However, a lightweight projection layer `nn.Conv2d(C_feat, C_lss, 1)` before lifting is trainable to transform VAE features into BEV-compatible features.

---

### 4.3 BEV Backbone `[NEW]`

**Purpose**: Refine raw splatted BEV features into a structured world state representation.

**Input**: `(B, T, C_lss, 200, 200)` - raw LSS output
**Output**: `(B, T, C_bev, 200, 200)` - refined BEV = world state z_t

**Architecture**: Lightweight ResNet-style CNN on BEV grid.

```
BEVBackbone:
  Conv2d(C_lss, 128, 3, padding=1) + BN + ReLU
  ResBlock(128, 128) x 2
  Conv2d(128, 128, 3, padding=1) + BN + ReLU
  ResBlock(128, 128) x 2
  Conv2d(128, C_bev, 1)   # C_bev = 128
```

**Key design choices**:
- No downsampling — BEV stays at 200x200. The frustum sampler handles spatial selection.
- Operates per-timestep independently. Temporal reasoning is left to the video transformer.
- Lightweight (~5M params) to keep training fast.

**Trainable**: Yes, fully.

---

### 4.4 Frustum Sampler `[NEW]`

**Purpose**: For a target camera, sample BEV features that are visible in that camera's frustum. Produces camera-specific tokens to feed the decoder's perceiver cross-attention.

**Input**:
- `bev_features`: `(B, T, C_bev, 200, 200)` - world state
- `target_intrinsics`: `(B, 3, 3)` - target camera intrinsics
- `target_extrinsics`: `(B, 4, 4)` - target camera sensor_to_vehicle

**Output**: `(B, T, N_tokens, C_bev)` - camera-specific BEV tokens

**Algorithm**:
```
1. Define a grid of 3D sample points within the target camera's frustum:
   - For each pixel (u, v) in a downsampled target image grid (e.g., 30x45 = 1350 points)
   - For each of D depth bins (e.g., D=4: [5m, 15m, 30m, 50m])
   - Backproject: P_cam = K_inv @ [u, v, 1] * d
   - Transform to ego: P_ego = extrinsics @ P_cam
   - Compute BEV coords: (bx, by) = (P_ego.xy + 50) / 0.5

2. Bilinear sample from bev_features at (bx, by) for each point
   -> (B, T, 30*45*4, C_bev) = (B, T, 5400, C_bev)

3. Collapse depth bins via learned attention or mean pooling:
   -> (B, T, 1350, C_bev)

N_tokens = 1350 per camera (30 height x 45 width, matching transformer's patch grid)
```

**Key design choices**:
- Sample grid matches the transformer's post-patch spatial resolution (30x45) for natural alignment with positional embeddings.
- Multiple depth bins capture features at different distances. Learned attention collapse lets the model choose which depth is most relevant per pixel.
- Frustum sampling is a **deterministic geometric operation** — given camera params and BEV, the sampling locations are fixed. No learning needed for the projection itself.
- A lightweight `nn.Linear(C_bev, inner_dim)` projects BEV features to the transformer's hidden dimension (1920) before feeding to perceiver cross-attention.

**Trainable**: Depth-bin attention collapse (small MLP) + projection linear layer.

---

### 4.5 Shared Decoder `[MODIFY]`

**Purpose**: Generate 5 target view videos simultaneously from BEV-derived tokens via diffusion.

**Base**: Existing `CrossTransformer3DModel` from `models/crosstransformer3d.py`.

**Modifications**:

#### 4.5.1 Multi-view batch processing

All 5 target views are processed as a batch:
- `hidden_states`: `(B*5, T_latent, C, H_latent, W_latent)` = `(B*5, 13, 16, 48, 84)` (after VAE temporal compression)
- `cross_latents` replaced by: `bev_tokens`: `(B*5, T_latent, N_tokens, C_bev)` per camera
- Each view in the batch receives its **own** camera-specific BEV tokens from the frustum sampler.

The existing perceiver cross-attention (`perceiver_cross_attention`, 15 blocks) attends:
- QUERY = denoising latents for this view
- KEY/VALUE = BEV tokens for this view's camera

This requires **no change** to the perceiver architecture itself — only the source of KEY/VALUE changes from `ref_patch_embed(cross_latents)` to `frustum_sampler(bev, camera_params)`.

#### 4.5.2 Cross-View Exchange Layers `[NEW]`

Inserted after every 6th CogVideoXBlock (5 insertion points: after blocks 5, 11, 17, 23, 29).

```python
class CrossViewExchangeLayer(nn.Module):
    """Lightweight cross-view communication via summary token exchange."""

    def __init__(self, dim=1920, num_summary_tokens=64, num_heads=8):
        self.summary_pool = nn.Linear(dim, num_summary_tokens)  # learned pooling
        self.norm_kv = nn.LayerNorm(dim)
        self.norm_q = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(dim, num_heads)
        self.proj_out = nn.Linear(dim, dim)

    def forward(self, hidden_states, num_views=5):
        """
        hidden_states: (B*5, seq_len, dim)
        Returns: (B*5, seq_len, dim) with cross-view information mixed in.
        """
        B5, S, D = hidden_states.shape
        B = B5 // num_views

        # Reshape to (B, 5, S, D)
        x = hidden_states.view(B, num_views, S, D)

        # Produce summary tokens per view: (B, 5, 64, D)
        weights = self.summary_pool(x).softmax(dim=2)  # (B, 5, S, 64)
        summaries = torch.einsum('bvsi,bvsd->bvid', weights.transpose(-1,-2), x)

        # Concatenate all views' summaries: (B, 5*64, D) = (B, 320, D)
        all_summaries = summaries.view(B, num_views * 64, D)

        # Each view attends to all summaries
        # Reshape for per-view cross-attention
        q = self.norm_q(x.view(B * num_views, S, D))  # (B*5, S, D)
        kv = self.norm_kv(all_summaries)  # (B, 320, D)
        kv = kv.unsqueeze(1).expand(-1, num_views, -1, -1)  # (B, 5, 320, D)
        kv = kv.reshape(B * num_views, 320, D)  # (B*5, 320, D)

        out, _ = self.cross_attn(q, kv, kv)  # (B*5, S, D)
        return hidden_states + self.proj_out(out)
```

**Memory cost**: O(seq_len x 320 x 5) per layer, negligible compared to self-attention.

#### 4.5.3 Camera pose injection

Each view's denoising latents receive a **camera pose embedding** added to positional embeddings.

```
pose_embedding = flatten(extrinsics_4x4) || flatten(intrinsics_3x3)
= 16 + 9 = 25 dims
-> MLP(25, 512, 1920) -> broadcast to all tokens
```

This tells the transformer "you are generating the rear_left camera" vs "you are generating the front_right camera". It is added once before the transformer blocks, not per-block.

**Existing code to build on**: `training/pose_conditioning.py` -> `build_target_pose_embedding()` already produces 25-dim pose vectors.

#### 4.5.4 What stays the same

- 30 CogVideoXBlocks: frozen, unchanged
- 15 PerceiverCrossAttention: trainable, unchanged architecture (only KEY/VALUE source changes)
- `ref_patch_embed`: still used to project BEV tokens to transformer hidden dim
- Diffusion schedule, noise prediction, VAE decode: all unchanged

---

### 4.6 View-Graph Consistency Module `[NEW]`

**Purpose**: Enforce pixel-level consistency between adjacent cameras in BEV overlap regions (Decision 006).

**Graph edges** (6 edges):
```
E = {
    (front, front_left),
    (front, front_right),
    (front_left, rear_left),
    (front_right, rear_right),
    (rear_left, rear),
    (rear_right, rear),
}
```

**Algorithm per edge (i, j)**:
```
1. Compute frustum overlap in BEV:
   - Project camera i's frustum onto BEV -> binary mask M_i (200x200)
   - Project camera j's frustum onto BEV -> binary mask M_j (200x200)
   - Overlap mask: O_ij = M_i AND M_j

2. Find corresponding pixels:
   - For each BEV cell in O_ij:
     - Project to camera i image plane -> (u_i, v_i)
     - Project to camera j image plane -> (u_j, v_j)
   - This gives a set of pixel correspondences between decoded images

3. Consistency loss:
   - Sample decoded RGB at (u_i, v_i) from view i output
   - Sample decoded RGB at (u_j, v_j) from view j output
   - L_edge = L1(RGB_i, RGB_j) over all correspondence pairs

4. Total graph loss:
   L_graph = (1 / |E|) * sum_{(i,j) in E} L_edge(i, j)
```

**Edge case handling**:
- If overlap area < threshold (e.g., < 100 BEV cells), skip that edge's loss for this sample.
- rear_left (70 deg) <-> rear (30 deg tele) will have small overlap. The threshold prevents noisy gradients from tiny overlap regions.

**Front camera edges**: For edges (front, front_left) and (front, front_right), the front camera is **not decoded** — it is the observed GT image. So the consistency loss compares GT front pixels against decoded front_left/front_right pixels in the overlap region. This is even stronger supervision than comparing two decoded images.

**Precomputation**: Frustum masks M_i are deterministic given camera params. They can be precomputed once per camera configuration (fixed rig) and cached as constant tensors.

---

## 5. Loss Functions

Total loss per training step:

```
L = lambda_rgb * L_rgb + lambda_depth * L_depth + lambda_graph * L_graph
```

### 5.1 Per-View RGB Reconstruction Loss (L_rgb)

Standard diffusion denoising loss on each target view:

```
L_rgb = (1/5) * sum_{c=1}^{5} MSE(predicted_noise_c, true_noise_c)
```

This is the existing diffusion training loss from `training/forward_stage1.py` -> `compute_stage1_loss()`, applied to each of the 5 views in the batch.

### 5.2 BEV Depth Loss (L_depth)

Supervise BEV geometry using LiDAR ground truth:

```
For each BEV cell (x, y):
  depth_pred = BEV height/occupancy at (x, y)
  depth_gt = LiDAR points splatted to BEV

L_depth = L1(depth_pred, depth_gt) over occupied cells
```

Implementation: The LSS encoder already projects LiDAR points to BEV. We add a lightweight depth prediction head on the BEV backbone output:

```python
bev_depth_head = nn.Conv2d(C_bev, 1, 1)  # predict height per BEV cell
```

Supervised by LiDAR point cloud projected to BEV (max height per cell as GT).

### 5.3 View-Graph Consistency Loss (L_graph)

As defined in Section 4.6.

### 5.4 Loss Weights (Training Schedule)

| Phase | Steps | lambda_rgb | lambda_depth | lambda_graph |
|-------|-------|-----------|-------------|-------------|
| Early (warmup) | 0 - 5K | 1.0 | 0.1 | 0.0 |
| Mid (add graph) | 5K - 15K | 1.0 | 0.1 | 0.01 -> 0.1 (linear ramp) |
| Late (full) | 15K - 30K | 1.0 | 0.1 | 0.1 |

Rationale (Decision 007): Start with RGB + depth to learn BEV encoding and view generation. Gradually add graph consistency once individual view quality stabilizes.

---

## 6. Data Pipeline

### 6.1 Dataset: `SixCamBEVDataset` `[NEW]`

**One sample** = one scene (UUID) at one random temporal window.

**__getitem__ output**:
```python
{
    # Metadata
    "uuid": str,

    # Video frames for all 6 cameras
    "all_frames": Tensor,          # (6, T, 3, H, W) where T=8, H=384, W=672
                                    # cam order: [front, front_left, front_right,
                                    #             rear_left, rear_right, rear]

    # LiDAR depth projected to each camera
    "all_depths": Tensor,          # (6, T, 1, H, W) from LiDAR projection

    # Camera calibration
    "all_intrinsics": Tensor,      # (6, 3, 3)
    "all_extrinsics": Tensor,      # (6, 4, 4) sensor_to_vehicle

    # Pre-split for convenience
    "source_frames": Tensor,       # (1, T, 3, H, W) = all_frames[0:1]
    "target_frames": Tensor,       # (5, T, 3, H, W) = all_frames[1:6]
    "target_intrinsics": Tensor,   # (5, 3, 3)
    "target_extrinsics": Tensor,   # (5, 4, 4)
}
```

**Sampling strategy**: Per-UUID random window (same as existing Stage1, Decision from baseline doc). With 8,299 UUIDs: `__len__ = 8299`, one epoch = 8299 / num_gpus steps.

**Temporal alignment**: All 6 cameras + LiDAR aligned by timestamp (reuse `select_aligned_frame_triplets` logic from `training/geometry_rig.py`).

### 6.2 LiDAR Depth Cache `[MODIFY]`

Current cache (`lidar_front_depth_cache_b0/`) only has front_wide depth for 4,181 UUIDs at 576x1024.

**Required**: LiDAR depth projected to **all 6 cameras** at **384x672**, for **8,299 UUIDs**.

**New cache layout**:
```
{cache_root}/fullseq_h_384_w_672/{uuid}/
  front_depth.pt           # existing format
  front_left_depth.pt      # [NEW]
  front_right_depth.pt     # [NEW]
  rear_left_depth.pt       # [NEW]
  rear_right_depth.pt      # [NEW]
  rear_depth.pt            # [NEW]
```

Each file: `{"depth_sequence": Tensor (T, 1, 384, 672), "source_indices": [...], ...}`

**Build command**: Extend `training/build_lidar_depth_cache.py` to iterate over all 6 cameras.

**Storage estimate**: 6 cameras x 0.29 GB/UUID x 8299 UUIDs = ~14.4 TB (fp16) or ~7.2 TB with compression.

**Phased approach**: Start with a subset (e.g., 500 UUIDs) for smoke testing, scale up after validation.

---

## 7. Training Configuration

### 7.1 Hardware

- **GPU**: H200 (141 GB VRAM per card)
- **Nodes**: 1-8 nodes x 8 GPUs = 8-64 GPUs
- **DDP**: DistributedDataParallel, 1 sample per GPU (each sample = 1 UUID with 5 target views)

### 7.2 Memory Budget (per GPU, Decision 005)

| Component | Memory |
|-----------|--------|
| Model weights (bf16, shared across views) | 4 GB |
| BEV encoder + backbone (new, ~55M params) | 1 GB |
| Optimizer states (trainable ~300M params, AdamW fp32) | 4 GB |
| 5x view transformer activations (gradient checkpointing ON) | 10 GB |
| VAE encode 6 cameras | 3 GB |
| BEV grid (200x200x128xT, bf16) | 1 GB |
| Cross-view exchange layers | 1 GB |
| View-graph loss computation | 2 GB |
| CUDA context + buffers | 5 GB |
| **Total** | **~31 GB** |
| **Remaining on H200** | **~110 GB** |

Gradient checkpointing is **required** for the 30 frozen CogVideoXBlocks to keep activation memory bounded.

### 7.3 Training Parameters

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| **Data** | | |
| UUIDs | 8,299 (start with 500 for smoke) | Full dataset |
| clip_length | 8 frames | Match existing TrajectoryCrafter training |
| output_size | 384 x 672 | Match existing, standard for CogVideoX |
| BEV range | +/-50m, 0.5m/cell, 200x200 | Decision 004 |
| target cameras | 5 (all except front) | Simultaneous generation |
| shuffle | True | Decision from baseline doc |
| **Optimization** | | |
| batch_size | 1 per GPU (= 5 views) | Memory budget allows it |
| GPUs | 8 (1 node) | Scale to more if needed |
| learning_rate | 1e-4 | Same as existing Stage 1 |
| optimizer | AdamW | Same as existing |
| num_steps | 30,000 | More complex task than 2-view baseline |
| **Trainable scope** | | |
| LSS projection layer | ~1M params | [NEW] |
| BEV backbone | ~5M params | [NEW] |
| Frustum sampler attention | ~2M params | [NEW] |
| Cross-view exchange layers x5 | ~50M params | [NEW] |
| Camera pose MLP | ~1M params | [NEW] |
| ref_patch_embed | ~0.1M params | [REUSE] |
| perceiver_cross_attention x15 | ~236M params | [REUSE] |
| BEV depth head | ~0.1M params | [NEW] |
| **Total trainable** | **~295M params** | |
| **Frozen** | | |
| VAE encoder + decoder | | |
| T5 text encoder | | |
| 30 CogVideoXBlocks | | |
| **Monitoring** | | |
| save_every | 2,000 | 15 checkpoints total |
| preview_every | 500 | Visual quality for all 5 views |

---

## 8. Trainable vs Frozen Parameter Map

```
CrossTransformer3DModel
  ├── patch_embed (CogVideoXPatchEmbed)          [FROZEN]
  ├── embedding_dropout                           [FROZEN]
  ├── transformer_blocks (x30 CogVideoXBlock)     [FROZEN]
  │     ├── norm1, norm2                          [FROZEN]
  │     ├── attn1 (self + text cross-attn)        [FROZEN]
  │     └── ff (feed-forward)                     [FROZEN]
  ├── norm_final                                  [FROZEN]
  ├── norm_out + proj_out                         [FROZEN]
  ├── ref_patch_embed (RefPatchEmbed)             [TRAINABLE]
  ├── perceiver_cross_attention (x15)             [TRAINABLE]
  └── cross_view_exchange (x5)                    [TRAINABLE, NEW]

BEV Pipeline (all new)
  ├── lss_projection (Conv2d)                     [TRAINABLE, NEW]
  ├── bev_backbone (ResNet-like CNN)              [TRAINABLE, NEW]
  ├── frustum_sampler (attention collapse + proj) [TRAINABLE, NEW]
  ├── camera_pose_mlp                             [TRAINABLE, NEW]
  └── bev_depth_head (Conv2d)                     [TRAINABLE, NEW]

Frozen models (inference only)
  ├── VAE encoder                                 [FROZEN]
  ├── VAE decoder                                 [FROZEN]
  └── T5 text encoder                             [FROZEN]
```

---

## 9. Inference Procedure (Current Phase: Teacher)

At training-validation / eval time (Teacher mode, all cameras available):

```
1. Read 6 camera video clips (8 frames each)
2. Project LiDAR depth to all 6 cameras
3. VAE encode all 6 cameras -> feature maps
4. LSS: lift features + depth to 3D, splat to BEV
5. BEV backbone: refine BEV features -> world state z_t
6. For each of 5 target cameras:
     Frustum sample from BEV -> camera-specific tokens
7. Run diffusion denoising loop (all 5 views in batch):
     - Cross-attention with camera-specific BEV tokens
     - Cross-view exchange every 6 blocks
     - Standard DDPM/DDIM schedule
8. VAE decode 5 target view latents -> RGB videos
```

**Future (Student phase, not this spec)**:
Replace step 1-4 with: front_wide video + monocular depth -> LSS partial BEV -> BEV completion network -> full BEV. Then steps 5-8 remain identical.

---

## 10. File Changes Summary

### New files to create

| File | Purpose |
|------|---------|
| `training/bev_encoder.py` | LSS encoder + BEV backbone |
| `training/frustum_sampler.py` | Camera frustum sampling from BEV |
| `training/cross_view_exchange.py` | Cross-view exchange layer module |
| `training/view_graph_loss.py` | BEV overlap consistency loss computation |
| `training/dataset_6cam_bev.py` | 6-camera BEV dataset class |
| `training/config_6cam_bev.py` | Configuration dataclass |
| `training/forward_6cam_bev.py` | Forward pass + all loss computation |
| `training/train_6cam_bev.py` | Main training loop |
| `training/validate_6cam_bev.py` | Validation + preview generation (5 views) |
| `training/build_6cam_lidar_cache.py` | LiDAR depth cache builder for all 6 cameras |
| `training/collate_6cam_bev.py` | Batch collation |

### Existing files to modify

| File | Change |
|------|--------|
| `models/crosstransformer3d.py` | Add cross_view_exchange insertion points in forward(); accept BEV tokens as cross_latents alternative; add camera pose embedding injection |
| `training/freeze.py` | Add freeze rules for new modules (BEV encoder trainable, exchange layers trainable) |
| `training/build_lidar_depth_cache.py` | Extend to support all 6 cameras (currently front_wide only) |

### Files to reuse as-is

| File | What we reuse |
|------|---------------|
| `training/geometry_rig.py` | `_sensor_to_vehicle()`, `_raw_camera_intrinsics()`, `_scaled_intrinsics()`, LiDAR projection utilities |
| `training/rig_parquet.py` | `discover_uuid_dirs()`, parquet reading |
| `training/pose_conditioning.py` | `build_target_pose_embedding()` |
| `training/distributed.py` | DDP utilities |
| `models/autoencoder_magvit.py` | VAE encode/decode |
| `models/pipeline_trajectorycrafter.py` | Inference pipeline (modify for 6cam later) |

---

## 11. Key Interfaces Between Modules

These are the tensor contracts that each module must satisfy. If an agent implements one module, it must produce/consume tensors matching these shapes exactly.

```
Image Backbone (VAE encoder)
  IN:  (B*6, T, 3, 384, 672)
  OUT: (B*6, T, 16, 48, 84)

LSS Encoder
  IN:  cam_features (B, 6, T, 16, 48, 84)
       cam_depths   (B, 6, T, 1, 384, 672)
       cam_K        (B, 6, 3, 3)         # at feature-map resolution
       cam_E        (B, 6, 4, 4)         # sensor_to_vehicle
  OUT: bev_raw      (B, T, 64, 200, 200)

BEV Backbone
  IN:  bev_raw      (B, T, 64, 200, 200)
  OUT: bev_features (B, T, 128, 200, 200)

BEV Depth Head
  IN:  bev_features (B, T, 128, 200, 200)
  OUT: bev_depth    (B, T, 1, 200, 200)

Frustum Sampler (per target camera)
  IN:  bev_features (B, T, 128, 200, 200)
       target_K     (B, 3, 3)
       target_E     (B, 4, 4)
  OUT: bev_tokens   (B, T, 1350, 1920)   # 30x45 grid, projected to transformer dim

CrossTransformer3DModel (shared decoder, 5 views batched)
  IN:  hidden_states        (B*5, 13, 16, 48, 84)   # noisy target latents
       bev_tokens           (B*5, 13, 1350, 1920)    # per-camera BEV tokens
       encoder_hidden_states (B*5, 226, 4096)         # text
       timestep             scalar
       camera_pose_emb      (B*5, 1920)               # broadcast to all tokens
  OUT: noise_pred           (B*5, 13, 16, 48, 84)

Cross-View Exchange Layer (inside decoder, x5)
  IN:  hidden_states (B*5, 17550, 1920)
  OUT: hidden_states (B*5, 17550, 1920)   # same shape, cross-view info mixed

View-Graph Consistency
  IN:  decoded_views (B, 5, T, 3, 384, 672)  # after VAE decode
       cam_params   (intrinsics, extrinsics for all 6 cameras)
  OUT: L_graph      scalar loss
```

---

## 12. What This Phase Will Tell Us

| Question | If Yes | If No |
|----------|--------|-------|
| Can BEV world state support multi-view generation? | Core hypothesis validated, proceed to Student distillation | BEV encoding needs rethinking, try learnable tokens (Decision 003 fallback) |
| Does simultaneous 5-view generation maintain consistency? | Cross-view exchange + BEV sharing is sufficient | Need stronger consistency mechanism |
| Does BEV overlap loss help? | View-graph consistency improves boundary regions | Remove it, rely on implicit BEV consistency |
| Is 8K UUIDs enough for 6-cam training? | Proceed | Need more data or augmentation |
| Does H200 memory budget hold? | Proceed to longer training | Need gradient accumulation or model parallelism |

---

## 13. Constraints and Non-Goals for This Phase

### This phase does NOT:
- Implement the Student branch (front-only inference) — that is Phase 2 (Decision 002)
- Use DepthCrafter (monocular depth) — LiDAR only for Teacher
- Implement temporal consistency loss — CogVideoX's temporal attention handles this implicitly
- Generate the front camera — front is always observed, only 5 target views are generated
- Support dynamic scene decomposition (static vs moving objects)
- Support long-horizon rollout (> 8 frames)

### Assumptions:
- LiDAR depth can be reliably projected to all 6 cameras using calibration data
- The fixed rig calibration is accurate and consistent across UUIDs
- 200x200 BEV at 0.5m resolution captures sufficient detail for view synthesis
- 8 frames at 30fps (~0.27 seconds) is enough temporal context per training sample
- CogVideoX's frozen temporal attention generalizes to driving multi-view generation

---

## 14. Glossary

| Term | Definition |
|------|------------|
| BEV | Bird's Eye View — top-down 2D representation of the 3D scene in ego coordinates |
| LSS | Lift-Splat-Shoot — method to transform 2D image features to BEV using known depth |
| Frustum | The 3D volume visible to a camera, defined by its intrinsics and near/far planes |
| Pillar | A vertical column in 3D space at a BEV grid cell; features in a pillar are pooled to produce one BEV feature |
| World state z_t | The BEV feature grid at time t — shared representation from which all views are decoded |
| Cross-view exchange | Lightweight attention mechanism where views share summary tokens for consistency |
| View graph | Fixed adjacency graph over the 6 cameras defining which pairs should be consistent |
| Perceiver cross-attention | Existing TrajectoryCrafter mechanism: denoising latents (Q) attend to reference tokens (KV) |
| Teacher | Training-time model using all 6 cameras + LiDAR (this phase) |
| Student | Future inference-time model using front camera only (Phase 2, not this spec) |
