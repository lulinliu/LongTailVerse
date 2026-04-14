# 6-Camera BEV World Model: Pipeline Reference (Current State vs Target)

> **Purpose**: Single-page reference for what the 6cam BEV pipeline is supposed to do, what the worktree actually implements, and where the gaps are.
>
> **Worktree**: `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/.worktrees/lulin-6cam-bev-world-model-v1/`
>
> **Spec**: [docs/superpowers/specs/2026-04-09-6cam-bev-world-model-design.md](superpowers/specs/2026-04-09-6cam-bev-world-model-design.md)
>
> **Status**: Shared-decoder training bridge is now connected. Non-smoke training constructs the real CogVideoX VAE + `CrossTransformer3DModel` stack with text/pose/noise conditioning, but RGB decode, learned depth supervision, and decoded-view validation are still not implemented.

---

## 1. What We're Building

A **shared-world-state multiview video generation model** for a fixed 6-camera driving rig:

- **Input**: 6 synchronized camera videos + 360-degree LiDAR + calibration
- **Output**: 5 target camera videos generated from a unified BEV world state
- **Core idea**: LSS lifts all cameras to a shared BEV grid, a shared decoder generates all 5 target views from camera-specific frustum-sampled BEV tokens

### Camera rig

| ID | Role | Sensor | FoV |
|---|---|---|---|
| 0 | source (observed) | front_wide | 120° |
| 1 | target | cross_left | 120° |
| 2 | target | cross_right | 120° |
| 3 | target | rear_left | 70° |
| 4 | target | rear_right | 70° |
| 5 | target | rear_tele | 30° |

### View graph (for consistency loss)

```
front <-> front_left <-> rear_left <-> rear
front <-> front_right <-> rear_right <-> rear
```

6 edges total.

---

## 2. Target Pipeline (per spec)

```
                        Training-time data (per sample)
                        ────────────────────────────────
all_frames     (B, 6, T, 3, 384, 672)
all_depths     (B, 6, T, 1, 384, 672)   ← LiDAR projected per camera
all_intrinsics (B, 6, 3, 3)
all_extrinsics (B, 6, 4, 4)
                        │
                        ▼
          ┌────────────────────────────────────┐
          │ 1. VAE Encoder [FROZEN, REUSE]     │
          │    CogVideoX VAE, 6 cams batched   │
          │    output: (B, 6, T', 16, 48, 84)  │
          └──────────────┬─────────────────────┘
                         │
          ┌──────────────▼─────────────────────┐
          │ 2. LSS Encoder [NEW, TRAINABLE]    │
          │    - lift features via known depth │
          │    - splat to BEV pillars          │
          │    - output (B, T', 64, 200, 200)  │
          └──────────────┬─────────────────────┘
                         │
          ┌──────────────▼─────────────────────┐
          │ 3. BEV Backbone [NEW, TRAINABLE]   │
          │    Lightweight ResNet on BEV       │
          │    output: (B, T', 128, 200, 200)  │
          │    = shared world state z_t        │
          └──────────────┬─────────────────────┘
                         │
                ┌────────┴─────────┐
                │                  │
     ┌──────────▼─────┐   ┌────────▼───────────┐
     │ 4a. Frustum    │   │ 4b. BEV Depth Head │
     │ Sampler x5     │   │ [NEW]              │
     │ [NEW]          │   │ Conv2d → 1ch       │
     │                │   │ → L_depth vs LiDAR │
     │ per target cam │   │     BEV GT         │
     │ output:        │   └────────────────────┘
     │ (B*5, T', 1350, 1920)
     └──────────┬─────┘
                │
     ┌──────────▼──────────────────────────────┐
     │ 5. Shared Decoder [MODIFY]              │
     │    CrossTransformer3DModel              │
     │    batch = 5 views stacked              │
     │                                         │
     │    inputs:                              │
     │      hidden_states = noisy target latents
     │      encoder_hidden_states = text emb   │
     │      cross_latents = BEV tokens per cam │
     │      camera_pose_emb = pose MLP(25→1920)│
     │                                         │
     │    30 CogVideoXBlock [FROZEN]           │
     │    15 PerceiverCrossAttention [TRAINABLE]│
     │    5 CrossViewExchange [NEW, TRAINABLE] │
     │      inserted after blocks 5,11,17,23,29│
     └──────────┬──────────────────────────────┘
                │
     ┌──────────▼──────────────────────────────┐
     │ 6. VAE Decode [FROZEN]                  │
     │    5 view latents → RGB videos          │
     │    (B*5, T, 3, 384, 672)                │
     └──────────┬──────────────────────────────┘
                │
     ┌──────────▼──────────────────────────────┐
     │ 7. Losses                               │
     │                                         │
     │    L_rgb = MSE(noise_pred, true_noise)  │
     │            (1/5 per target view)        │
     │                                         │
     │    L_depth = L1(bev_depth_pred,         │
     │                 lidar_bev_gt)           │
     │                                         │
     │    L_graph = L1 over decoded views      │
     │              at BEV-overlap pixels      │
     │              across 6 edges             │
     │              (min overlap: 100 cells)    │
     │                                         │
     │    L = 1.0*L_rgb + 0.1*L_depth + λ*L_graph
     │         (λ ramps 0→0.1 over training)  │
     └─────────────────────────────────────────┘
```

---

## 3. Module Status

### Legend

| Symbol | Meaning |
|---|---|
| ✅ | Real implementation, matches spec |
| ⚠️ | Exists but buggy or incomplete |
| 🔴 | Placeholder / dummy |
| ❌ | Missing entirely |

### Module table

| # | Module | File | Status | Notes |
|---|---|---|---|---|
| 1 | VAE Encoder | [train_6cam_bev.py](.worktrees/lulin-6cam-bev-world-model-v1/training/train_6cam_bev.py) | ⚠️ | Non-smoke path now uses the real CogVideoX VAE via a frame-wise encode bridge to preserve per-frame BEV alignment; smoke path still uses `_fake_vae_encode` |
| 2 | LSS Encoder | [bev_encoder.py](.worktrees/lulin-6cam-bev-world-model-v1/training/bev_encoder.py) | ✅ | LSS + BEV backbone combined |
| 3 | BEV Backbone | same file | ✅ | Lightweight CNN over BEV grid |
| 4a | Frustum Sampler | [frustum_sampler.py](.worktrees/lulin-6cam-bev-world-model-v1/training/frustum_sampler.py) | ✅ | Now accepts explicit target image size and samples over full-image coordinates |
| 4b | BEV Depth Head | — | 🔴 | No depth head module; `bev_depth` comes from LSS splat average, not a learned head |
| 5a | Shared Decoder | [models/crosstransformer3d.py](.worktrees/lulin-6cam-bev-world-model-v1/models/crosstransformer3d.py) | ✅ | Non-smoke training now loads the real decoder and calls it with `cross_latents`, text embeddings, timesteps, inpaint latents, and `camera_pose_emb` |
| 5b | Cross-View Exchange | [cross_view_exchange.py](.worktrees/lulin-6cam-bev-world-model-v1/training/cross_view_exchange.py) | ✅ | Module implemented, wired into `crosstransformer3d.py` |
| 5c | Pose MLP (25→1920) | [pose_conditioning.py](.worktrees/lulin-6cam-bev-world-model-v1/training/pose_conditioning.py) | ✅ | Trainable `CameraPoseConditioner` now projects flattened extrinsics/intrinsics to decoder hidden size and is passed into the decoder |
| 6 | VAE Decode | — | 🔴 | No decode step; no decoded RGB produced at train time |
| 7a | L_rgb | [forward_6cam_bev.py](.worktrees/lulin-6cam-bev-world-model-v1/training/forward_6cam_bev.py) | ✅ | Diffusion loss now uses the real decoder contract; non-smoke path uses scheduler-aware noise targets |
| 7b | L_depth | [forward_6cam_bev.py:95](.worktrees/lulin-6cam-bev-world-model-v1/training/forward_6cam_bev.py#L95) | 🔴 | `bev_depth.abs().mean()` — no LiDAR BEV GT supervision |
| 7c | L_graph | [forward_6cam_bev.py](.worktrees/lulin-6cam-bev-world-model-v1/training/forward_6cam_bev.py) | 🔴 | Still passes GT `all_frames`, not decoded views, but `graph_overlap_min_cells` is now threaded through correctly |
| 8 | Dataset | [dataset_6cam_bev.py](.worktrees/lulin-6cam-bev-world-model-v1/training/dataset_6cam_bev.py) | ✅ | Real dataset class; also has `build_synthetic_6cam_batch()` helper |
| 9 | LiDAR cache builder | [build_6cam_lidar_cache.py](.worktrees/lulin-6cam-bev-world-model-v1/training/build_6cam_lidar_cache.py) | ✅ | 6-camera LiDAR projection at 384x672 |
| 10 | Train loop | [train_6cam_bev.py](.worktrees/lulin-6cam-bev-world-model-v1/training/train_6cam_bev.py) | ⚠️ | Smoke path still uses tiny fake components for fast tests, but normal path now loads real stage-1 components, applies freeze policy, and checkpoints pose/decoder state |
| 11 | Validation | `validate_6cam_bev.py` | ❌ | File does not exist |
| 12 | Integration tests | — | ⚠️ | Synthetic coverage now includes real decoder-contract and real-loader bridge tests, but there is still no real-data end-to-end step test |

---

## 4. What Actually Runs Today (Current End-to-End)

There are now two execution modes:

- `--synthetic-smoke`: tiny fake VAE + tiny decoder for fast tests and checkpoint smoke
- normal path: real CogVideoX VAE encode bridge + real `CrossTransformer3DModel` bridge

The normal-path execution trace is now:

```
Batch (real dataset OR synthetic)
  │
  ├── all_frames   (B, 6, T, 3, 384, 672)
  ├── all_depths   (B, 6, T, 1, 384, 672)
  ├── all_intrinsics, all_extrinsics
  └── target_frames, target_intrinsics, target_extrinsics
         │
         ▼
  ┌─────────────────────────────────────────┐
  │ frame-wise real VAE encode              │  ⚠️ REAL BRIDGE
  │   encodes each frame independently so   │
  │   latent T stays aligned with BEV T     │
  │   → (6B, T, 16, H/8, W/8)               │
  └──────────────┬──────────────────────────┘
                 │
  ┌──────────────▼──────────────────────────┐
  │ bev_encoder(cam_features, depth, ...)   │  ✅ REAL
  │ → bev_features (B, T, 128, 200, 200)    │
  │ → bev_depth    (B, T, 1,   200, 200)    │
  └──────────────┬──────────────────────────┘
                 │
  ┌──────────────▼──────────────────────────┐
  │ frustum_sampler(bev, K_tgt, T_tgt) x5   │  ✅
  │ → bev_tokens (B*5, T, 1350, 1920)       │
  │   using full target image coordinates   │
  └──────────────┬──────────────────────────┘
                 │
  ┌──────────────▼──────────────────────────┐
  │ frame-wise real VAE encode              │  ⚠️ REAL BRIDGE
  │ → target_latents                        │
  │ noise scheduler samples timesteps       │
  │ noisy_latents = add_noise(...)          │
  └──────────────┬──────────────────────────┘
                 │
  ┌──────────────▼──────────────────────────┐
  │ CrossTransformer3DModel(...)            │  ✅ REAL
  │   hidden_states      = noisy latents    │
  │   encoder_hidden     = text embeds      │
  │   cross_latents      = BEV tokens       │
  │   camera_pose_emb    = pose MLP output  │
  └──────────────┬──────────────────────────┘
                 │
  ┌──────────────▼──────────────────────────┐
  │ L_rgb    = MSE(noise_pred, target)      │  ✅
  │ L_depth  = bev_depth.abs().mean()       │  🔴 placeholder
  │ L_graph  = f(all_frames GT, edges)      │  🔴 wrong input
  │            min_overlap=config value      │
  │ total    = 1.0*rgb + 0.1*dep + λ*graph  │
  └──────────────┬──────────────────────────┘
                 │
                 ▼
         backward() + AdamW.step()
         │
         └── trains: bev_encoder + frustum_sampler
             + pose MLP + decoder cross-conditioning modules
```

**Net effect**: the main multiview diffusion bridge is now real: BEV features condition the actual decoder, pose conditioning is live, and optimizer updates reach the BEV modules plus the decoder bridge modules. The remaining missing pieces are decoded RGB supervision/validation, a learned BEV depth head, and graph loss on predictions instead of GT frames.

---

## 5. Parameter Map (Target vs Current)

### Spec target (~295M trainable params)

| Component | Params | Spec status | Current status |
|---|---|---|---|
| LSS projection | ~1M | TRAINABLE | ✅ exists in `bev_encoder.py` |
| BEV backbone | ~5M | TRAINABLE | ✅ exists |
| Frustum sampler attention | ~2M | TRAINABLE | ✅ exists and now uses full-image coords |
| Cross-view exchange x5 | ~50M | TRAINABLE | ✅ implemented and reached through the real decoder path |
| Camera pose MLP | ~1M | TRAINABLE | ✅ implemented as `CameraPoseConditioner` |
| `ref_patch_embed` | ~0.1M | REUSE | ⚠️ loaded but intentionally frozen in the 4D-token bridge path |
| `perceiver_cross_attention` x15 | ~236M | REUSE | ✅ reached and trainable through the real decoder bridge |
| BEV depth head | ~0.1M | TRAINABLE | ❌ not implemented |

### Frozen (current intended)

- VAE encoder + decoder weights → ✅ reused, frozen in non-smoke path
- T5 text encoder → ✅ reused for prompt embeddings, frozen
- Base CogVideoX blocks → ✅ loaded and frozen via stage-1 freeze policy

### Current actual trainable (what gets optimizer updates)

- `bev_encoder` (LSS + backbone)
- `frustum_sampler`
- `pose_conditioner`
- decoder cross-conditioning modules selected by freeze policy (`perceiver_cross_attention`, `cross_view_exchange`)

This is now a real shared-world-state conditioning path, but not yet the full spec because decode/validation/depth-head pieces are still missing.

---

## 6. Gap List (ordered by blocking impact)

### P0 — now fixed on this branch

1. **Real decoder bridge**: normal training path now loads `CrossTransformer3DModel` instead of `_DummyDecoder`
2. **Real VAE bridge**: normal path now uses the real CogVideoX VAE for source/target encode
3. **Decoder call signature**: `compute_6cam_bev_losses()` now passes `cross_latents`, text embeddings, timesteps, inpaint latents, rotary embeddings, and `camera_pose_emb`
4. **Token-compatible decoder path**: `CrossTransformer3DModel` now accepts 4D tokenized `cross_latents` and skips `ref_patch_embed` when tokens are already projected
5. **Pose MLP**: `CameraPoseConditioner` is implemented and wired into the decoder path
6. **Frustum coverage fix**: sampler now covers full target-image coordinates

### P1 — required for spec-correct training

7. **VAE decode + preview/validation**: decode predicted target latents back to RGB and write validation previews
8. **Real depth supervision**: add `bev_depth_head = nn.Conv2d(C_bev, 1, 1)` in bev_encoder, compute `L_depth = L1(head(bev_features), lidar_bev_gt)` where `lidar_bev_gt` = LiDAR points splatted to BEV with max-height-per-cell GT
9. **Real graph loss**: pass **decoded views** (not GT `all_frames`) to `compute_view_graph_loss`

### P2 — next correctness / confidence steps

10. **Real-data integration test**: one smoke test that reads a real UUID from `data_ft/by_uuid` through `SixCamBEVDataset`, runs one step with real VAE + real decoder, checks shapes and that loss is finite
11. **Training-time decode sanity check**: optional lightweight decoded-frame sanity metric to catch silent bridge regressions
12. **Decide whether to keep frame-wise VAE encode**: it is the safest choice for BEV-time alignment today, but we should validate whether temporal VAE compression can be reintroduced later without breaking geometry alignment

---

## 7. Bottom Line

**What works now**: Dataset, LiDAR cache, BEV encoder, frustum sampler, pose conditioner, real decoder bridge, stage-1 model loading, freeze logic, and synthetic tests that verify the real decoder contract and non-smoke loader bridge.

**What still doesn't**: RGB decode/preview, learned BEV depth supervision, and graph loss on decoded predictions.

**Conceptually**: This worktree is no longer just training a BEV encoder against dummy losses. It now trains a real shared-world-state conditioning path into the multiview decoder. What remains is turning that training bridge into a fully spec-complete generation pipeline.

**To get to a spec-complete training run**, P1 is next. P2 is the confidence/cleanup layer before larger-scale experiments.
