# Wan2.1 14B Backbone Migration Design (for 6cam BEV World Model)

> **Purpose**: Detailed design for replacing the CogVideoX-Fun 5B backbone with Wan2.1 14B in the 6-camera BEV world model pipeline. Covers both training and inference.
>
> **Linked docs**:
> - Spec: [superpowers/specs/2026-04-09-6cam-bev-world-model-design.md](superpowers/specs/2026-04-09-6cam-bev-world-model-design.md)
> - Current state: [6cam_bev_pipeline_current_state.md](6cam_bev_pipeline_current_state.md)
>
> **Status**: Design proposal. Not yet implemented.
>
> **TL;DR**: Switching to Wan2.1 14B is architecturally cleaner than it would be for vanilla TrajectoryCrafter because the BEV design already discards the TrajectoryCrafter-specific conditioning. The 33-ch input goes back to 16-ch, and only the video prior itself is replaced. Main costs: 2x model size, rewrite of decoder bridge for Wan2.1 block signatures, VAE switch, and text encoder switch.

---

## 1. Why This Migration Makes Sense Specifically in BEV Context

In the BEV design, we **already write off** the TrajectoryCrafter-specific parts:

| TrajectoryCrafter asset | Used in vanilla TC? | Used in BEV design? | Transferable to Wan2.1? |
|---|---|---|---|
| 33-ch input (16 noisy + 16 inpaint + 1 mask) | Yes — critical | **No** — BEV replaces inpaint+mask | N/A |
| `ref_patch_embed` (5D video latents → tokens) | Yes — critical | **Partial** — input shape changes to `(B,T,N,D)` BEV tokens | N/A (needs rewrite anyway) |
| `perceiver_cross_attention` x15 trained weights | Yes — critical | **Marginal** — KV semantics change from video to BEV tokens | Very weak initialization value |
| CogVideoX 30 frozen blocks (video prior) | Yes — backbone | Yes — backbone | ❌ replaced by Wan2.1 blocks |

**Net loss from switching in BEV scenario**: only the CogVideoX 30 frozen blocks (video prior). Everything else is being rebuilt anyway.

**Net gain**: Wan2.1 14B's much stronger video prior, native 720p support, better motion dynamics.

---

## 2. Wan2.1 14B Architecture Reference

### 2.1 Key specs

| Item | Wan2.1 14B | CogVideoX-Fun 5B (current) |
|---|---|---|
| Total parameters | ~14B | ~5B |
| Transformer blocks | 40 | 30 |
| Hidden dim (inner_dim) | 5120 | 1920 |
| Num attention heads | 40 | 30 |
| Head dim | 128 | 64 |
| FFN dim | 13824 | ~7680 |
| VAE latent channels | 16 | 16 |
| VAE spatial compression | 8x | 8x |
| VAE temporal compression | 4x (causal) | 4x |
| Text encoder | umT5-XXL (~11B, multilingual) | T5-XXL (~11B, English) |
| Native resolution | 480p / 720p | ~480p (384x672 used) |
| Scheduler | Flow Matching | DDIM / v-prediction |
| Variants | T2V-14B, I2V-14B | T2V (Fun-InP variant here) |

### 2.2 Transformer block structure

```python
# Wan2.1 block (simplified)
class WanBlock(nn.Module):
    def forward(self, x, context, timestep_emb, rope):
        # 1. Self-attention on video tokens (with RoPE 3D)
        x = x + self_attn(norm1(x) + modulate(timestep_emb), rope)
        # 2. Cross-attention to text (umT5 embeddings)
        x = x + cross_attn(norm2(x), context)
        # 3. FFN
        x = x + ffn(norm3(x) + modulate(timestep_emb))
        return x
```

Same high-level structure as CogVideoX: self-attn → cross-attn (text) → FFN. We can insert BEV cross-attention and cross-view exchange the same way we would for CogVideoX, just with `dim=5120` instead of `1920`.

### 2.3 Scheduler difference (important)

| | CogVideoX | Wan2.1 |
|---|---|---|
| Schedule | DDIM, epsilon or v-prediction | Flow Matching |
| Forward noise | `x_noisy = sqrt(α_t) x_0 + sqrt(1-α_t) ε` | `x_noisy = (1-t) x_0 + t ε` |
| Training target | `ε` (or `v`) | `ε - x_0` (velocity) |
| Loss | `MSE(pred, ε)` | `MSE(pred, ε - x_0)` |
| Inference | DDIM step with α schedule | Euler step with linear t schedule |

Switching the scheduler changes `forward_6cam_bev.py` loss computation. Minor code change, but must be careful about sign conventions.

---

## 3. Pipeline Mapping: CogVideoX → Wan2.1

### 3.1 End-to-end architecture (new)

```
Training-time data (per sample)
─────────────────────────────────
all_frames     (B, 6, T, 3, 384, 672)  or  (B, 6, T, 3, 480, 832) if upscaling
all_depths     (B, 6, T, 1, H, W)       ← LiDAR projected per camera
all_intrinsics (B, 6, 3, 3)
all_extrinsics (B, 6, 4, 4)
text_prompt    "driving scene with front_left, front_right, ... views"
                        │
                        ▼
          ┌─────────────────────────────────────┐
          │ 1. Wan-VAE Encoder [FROZEN, NEW]    │
          │    16ch latent, 8x spatial, 4x temp │
          │    output: (B, 6, T', 16, H/8, W/8) │
          │    (replaces CogVideoX VAE)         │
          └──────────────┬──────────────────────┘
                         │
          ┌──────────────▼──────────────────────┐
          │ 2. LSS Encoder [NEW, TRAINABLE]     │
          │    input: 16ch VAE features         │
          │    (same as current BEV design)     │
          │    output: (B, T', 64, 200, 200)    │
          └──────────────┬──────────────────────┘
                         │
          ┌──────────────▼──────────────────────┐
          │ 3. BEV Backbone [NEW, TRAINABLE]    │
          │    Lightweight ResNet on BEV        │
          │    output: (B, T', 128, 200, 200)   │
          └──────────────┬──────────────────────┘
                         │
                ┌────────┴─────────┐
                │                  │
     ┌──────────▼─────┐   ┌────────▼──────────┐
     │ 4a. Frustum    │   │ 4b. BEV Depth     │
     │ Sampler x5     │   │ Head [NEW]        │
     │ [NEW, dim=5120]│   └───────────────────┘
     │                │
     │ output:        │
     │ (B*5, T', 1350, 5120)  ← dim upgraded
     └──────────┬─────┘
                │
     ┌──────────▼────────────────────────────────┐
     │ 5. Wan2.1 14B Decoder [MODIFY, NEW WEIGHTS]│
     │                                           │
     │    hidden_states = noisy target latents   │
     │      (B*5, T', 16, 48, 84)  ← 16ch (not 33)
     │    context = umT5 text emb                │
     │    cross_latents = BEV tokens (5120-dim)  │
     │    camera_pose_emb = pose MLP(25 → 5120)  │
     │                                           │
     │    40 WanBlocks [FROZEN]                  │
     │    20 PerceiverCrossAttention [TRAINABLE] │
     │      inserted every 2 blocks              │
     │    5-7 CrossViewExchange [TRAINABLE]      │
     │      inserted every ~6-8 blocks           │
     └──────────┬────────────────────────────────┘
                │
     ┌──────────▼────────────────────────────────┐
     │ 6. Wan-VAE Decode [FROZEN]                │
     │    5 view latents → RGB videos            │
     │    (B*5, T, 3, 384, 672)                  │
     └──────────┬────────────────────────────────┘
                │
     ┌──────────▼────────────────────────────────┐
     │ 7. Losses (Flow Matching)                 │
     │                                           │
     │    L_rgb = MSE(pred, target_velocity)     │
     │                                           │
     │    L_depth = L1(bev_depth, lidar_bev_gt)  │
     │                                           │
     │    L_graph = L1 over decoded views        │
     │              (min_overlap: 100 cells)     │
     │                                           │
     │    L = 1.0*L_rgb + 0.1*L_depth + λ*L_graph│
     └───────────────────────────────────────────┘
```

### 3.2 Module-by-module changes

| Module | Current (CogVideoX) | New (Wan2.1 14B) |
|---|---|---|
| VAE encode/decode | `AutoencoderKLCogVideoX`, 16ch, 8x | **Wan-VAE**, 16ch, 8x (both similar, feature statistics differ) |
| Text encoder | T5 (English) | **umT5-XXL** (multilingual) |
| Main transformer | 30 CogVideoXBlock, dim=1920 | **40 WanBlock**, dim=5120 |
| Noise scheduler | CogVideoXDDIMScheduler | **FlowMatchEulerDiscreteScheduler** |
| Input channels | 33 (16 noisy + 16 inpaint + 1 mask) | **16** (noisy only; BEV replaces inpaint) |
| Patch embed | `CogVideoXPatchEmbed(33ch)` | **Wan2.1 native 16-ch patch embed** (reuse) |
| Ref patch embed | `RefPatchEmbed` for 5D video | **BEV token projector** `nn.Linear(128, 5120)` |
| Perceiver cross-attn | 15 blocks, dim=1920, ~236M | **20 blocks, dim=5120, ~2.1B** (much larger!) |
| Cross-view exchange | 5 blocks, dim=1920 | **5-7 blocks, dim=5120** |
| Pose MLP | 25 → 1920 | **25 → 5120** |
| Positional encoding | 3D sincos / RoPE | **RoPE 3D (native Wan2.1)** |

### 3.3 Simplifications thanks to BEV + Wan2.1

Two things actually get **simpler** vs the current CogVideoX + BEV setup:

1. **No 33-ch hacked patch embed**: BEV design doesn't need inpaint channels. Wan2.1's native 16-ch patch embed works directly.
2. **No ref_patch_embed weight porting**: BEV tokens go through a fresh `nn.Linear(C_bev=128, 5120)` projector. No need to reshape to match CogVideoX's `RefPatchEmbed` 5D quirk.

---

## 4. Training Pipeline Design

### 4.1 Data flow (per step)

```
# Input batch (same as current BEV dataset, no change needed)
batch = {
    "all_frames":      (B, 6, T, 3, H, W),
    "all_depths":      (B, 6, T, 1, H, W),     # LiDAR
    "all_intrinsics":  (B, 6, 3, 3),
    "all_extrinsics":  (B, 6, 4, 4),
    "target_frames":   (B, 5, T, 3, H, W),
    "target_intrinsics": (B, 5, 3, 3),
    "target_extrinsics": (B, 5, 4, 4),
}

# 1. VAE encode all cameras (frame-wise to preserve T alignment)
cam_features = wan_vae.encode(rearrange(all_frames, "b n t c h w -> (b n) c t h w"))
cam_features = rearrange(cam_features, "(b n) c t h w -> b n t c h w", n=6)
# → (B, 6, T', 16, H/8, W/8)   where T' = ceil(T/4) for Wan-VAE 4x temporal

# 2. BEV pipeline (unchanged)
bev_features, bev_depth = bev_encoder(cam_features, all_depths, all_intrinsics, all_extrinsics)
# bev_features: (B, T, 128, 200, 200)   - at full T, not T'? (see Section 4.4)

# 3. Frustum sampler per target view, project to Wan2.1 dim
bev_tokens = []
for v in range(5):
    tokens_v = frustum_sampler(bev_features, target_intrinsics[:, v], target_extrinsics[:, v])
    tokens_v = bev_to_wan_dim(tokens_v)   # (B, T, 1350, 128) → (B, T, 1350, 5120)
    bev_tokens.append(tokens_v)
bev_tokens = torch.cat(bev_tokens, dim=0)  # (B*5, T, 1350, 5120)

# 4. Text embedding (fixed prompt per sample)
text_emb = umT5.encode("driving scene from multi-camera rig, daytime, urban")
# (B, seq_len, umT5_dim)

# 5. VAE encode target frames
target_latents = wan_vae.encode(rearrange(target_frames, "b n t c h w -> (b n) c t h w"))
# (B*5, 16, T', H/8, W/8)

# 6. Flow Matching noise
t = torch.rand(B*5, device=device)                   # continuous t in [0, 1]
noise = torch.randn_like(target_latents)
noisy_latents = (1 - t) * target_latents + t * noise  # linear interpolation
velocity_target = noise - target_latents              # Flow Matching target

# 7. Pose embedding
pose_25d = build_pose_embedding(target_extrinsics, target_intrinsics)  # (B*5, 25)
pose_emb = pose_mlp(pose_25d)                                            # (B*5, 5120)

# 8. Wan2.1 decoder forward
pred = wan_decoder(
    hidden_states = noisy_latents,           # (B*5, T', 16, H/8, W/8)
    timestep = t,
    context = text_emb,                      # cross-attn to text
    bev_tokens = bev_tokens,                 # cross-attn to BEV per view
    pose_emb = pose_emb,                     # added to hidden_states
)
# pred: (B*5, T', 16, H/8, W/8)  predicted velocity

# 9. Losses
L_rgb   = F.mse_loss(pred, velocity_target)
L_depth = F.l1_loss(bev_depth_head(bev_features), lidar_bev_gt)
L_graph = view_graph_loss(decoded_views, edges, min_overlap=100)   # decoded via VAE
                                                                   # only in late training
L = 1.0*L_rgb + 0.1*L_depth + lambda_graph*L_graph
```

### 4.2 Freeze policy

| Component | Status | Param count (approx) |
|---|---|---|
| Wan2.1 40 WanBlocks | **FROZEN** | ~14B |
| Wan-VAE encode/decode | FROZEN | ~0.4B |
| umT5 text encoder | FROZEN | ~11B (can offload to CPU) |
| BEV encoder (LSS + backbone) | TRAINABLE | ~55M |
| Frustum sampler + bev_to_wan_dim projector | TRAINABLE | ~10M (projector alone ~0.6M) |
| Perceiver cross-attn x20, dim=5120 | TRAINABLE | **~2.1B** |
| Cross-view exchange x5-7, dim=5120 | TRAINABLE | ~150M |
| Pose MLP (25→5120) | TRAINABLE | ~13M (wider intermediate) |
| BEV depth head | TRAINABLE | ~0.1M |
| **Total trainable** | | **~2.3B** |

Note: the perceiver cross-attention jumps from ~236M (CogVideoX 1920-dim) to ~2.1B (Wan2.1 5120-dim). This is a **10x increase** in trainable params. You can dial this down by reducing the number of insertion points (e.g., every 4 blocks instead of every 2).

### 4.3 Memory budget per GPU

Targeting H200 (141 GB VRAM). Assumes bf16 compute, fp32 optimizer.

| Component | Memory |
|---|---|
| Wan2.1 14B weights (bf16, frozen, shared) | 26 GB |
| Wan-VAE weights (bf16, frozen) | 1 GB |
| umT5 text encoder (bf16, can CPU-offload) | 20 GB (or 0 if offloaded) |
| Trainable weights (bf16) | ~5 GB |
| Optimizer states (AdamW fp32 for ~2.3B trainable) | ~28 GB (2 moments × 4 bytes × 2.3B = 18 GB, plus gradients in fp32 = 9 GB) |
| Activations (gradient checkpointing ON) for 40 WanBlocks | ~15 GB |
| 5-view batched activations | ~10 GB |
| BEV grid + LSS buffers | ~2 GB |
| VAE encode/decode buffers | ~3 GB |
| CUDA context + fragmentation | ~8 GB |
| **Total (with text CPU-offload)** | **~98 GB** |
| **Total (text on GPU)** | **~118 GB** |

Feasible on H200 with:
- **Gradient checkpointing REQUIRED** (on both frozen and trainable blocks)
- **Text encoder CPU offload** (umT5 is huge, only used once per batch)
- **VAE encode done in fp16, freed after use** (don't keep all 6-camera features resident)
- **FSDP for the trainable 2.3B** may help by sharding optimizer states across GPUs

### 4.4 Temporal alignment issue

Wan-VAE compresses temporal 4x (causal). CogVideoX VAE does the same.

- Input T frames → T' = (T-1)//4 + 1 latent frames
- For T=8: T' = 2 latent frames

**Issue**: BEV encoder operates at input resolution `T` (not compressed), because LiDAR depth is per-frame raw. But decoder operates on T' latents.

**Resolution**: Either
- (a) Compress BEV temporally after encoding (pool/stride) to match T'
- (b) Frustum sampler upsamples BEV tokens back to T' length for decoder

Current BEV design (CogVideoX) has the same issue. Decision deferred to implementation.

### 4.5 Training schedule

| Phase | Steps | λ_rgb | λ_depth | λ_graph | Notes |
|---|---|---|---|---|---|
| Warmup | 0 - 3K | 1.0 | 0.1 | 0.0 | Only RGB + depth; no graph; no VAE decode |
| Mid | 3K - 15K | 1.0 | 0.1 | 0.01 → 0.1 linear ramp | Start decoding sample views for L_graph |
| Late | 15K - 40K | 1.0 | 0.1 | 0.1 | Full supervision |

Longer schedule than CogVideoX (30K → 40K) because:
- Wan2.1 14B decoder is larger, more capacity to adapt
- Cross-attention modules start from random init (no TrajectoryCrafter prior)

### 4.6 Hyperparameters

| Parameter | Value |
|---|---|
| Learning rate | **5e-5** (lower than 1e-4 used for CogVideoX because of larger param count) |
| Optimizer | AdamW, β=(0.9, 0.95), wd=0.1 |
| LR schedule | Linear warmup 500 steps → constant |
| Grad clip | 1.0 |
| Grad accum | 1-4 (tune based on global batch) |
| Batch size | 1 per GPU (= 5 views stacked) |
| GPUs | **16 minimum** (memory + compute) |
| Precision | bf16 compute, fp32 optimizer |
| Save_every | 2,000 |
| Preview_every | 500 (decode + save 5 views) |

---

## 5. Inference Pipeline Design

### 5.1 Two modes

**Mode 1: Teacher (training-time eval, all cameras available)**

Same as training forward pass, but run the diffusion loop for N steps and VAE decode outputs to RGB.

```python
# Teacher inference
batch = load_all_6_cameras(uuid)
text_emb = umT5.encode(prompt)
cam_features = wan_vae.encode(batch.all_frames)
bev_features, _ = bev_encoder(...)
bev_tokens = [frustum_sampler(bev, K, E) for cam in target_cams]
bev_tokens = project_to_5120(bev_tokens)

# Start from pure noise
latents = torch.randn(B*5, T', 16, H/8, W/8)
timesteps = scheduler.set_timesteps(num_inference_steps=50)

for t in timesteps:
    pred = wan_decoder(latents, t, text_emb, bev_tokens, pose_emb)
    latents = scheduler.step(pred, t, latents).prev_sample

# VAE decode
videos = wan_vae.decode(latents)  # (B*5, T, 3, H, W)
```

**Mode 2: Student (deployment, only front camera available)**

Requires a BEV completion step to fill in the unseen cameras:

```python
# Student inference
front_video = load_front_camera(uuid)
front_depth = depthcrafter(front_video)          # monocular depth
front_pose = given_or_estimated

# Build partial BEV from front camera only
front_features = wan_vae.encode(front_video)
partial_bev = lss_encode_single_cam(front_features, front_depth, K_front, E_front)

# BEV completion network (NEW, trained separately)
full_bev = bev_completion_net(partial_bev, front_pose)

# Proceed as Teacher mode from here
bev_tokens = [frustum_sampler(full_bev, K, E) for cam in target_cams]
...  # same diffusion loop
```

### 5.2 Inference parameters

| Parameter | Value |
|---|---|
| Num inference steps | **30-50** (Flow Matching converges faster than DDIM) |
| Guidance scale | 5.0 (CFG on text) |
| Sampler | Euler (Flow Matching default) |
| Output FPS | match input (30 fps) |
| Output resolution | 384x672 (or 480x832 if upgraded) |

### 5.3 Classifier-Free Guidance (CFG)

CFG on text conditioning:
```python
pred_cond   = decoder(latents, t, text_emb, bev_tokens, pose_emb)
pred_uncond = decoder(latents, t, null_text_emb, bev_tokens, pose_emb)
pred = pred_uncond + guidance * (pred_cond - pred_uncond)
```

CFG on BEV tokens is optional (typically not used — BEV is deterministic conditioning).

### 5.4 Throughput estimate

| Setup | Time per 8-frame clip |
|---|---|
| Teacher, 50 steps, 1x H200, FP16 | ~30-45 sec |
| Student, 50 steps, 1x H200 (+ DepthCrafter + BEV completion) | ~60-90 sec |

---

## 6. Implementation Plan

### 6.1 Files to create

| File | Purpose |
|---|---|
| `models/wan_transformer.py` | Wrapped Wan2.1 14B transformer with BEV conditioning hooks |
| `models/wan_cross_conditioning.py` | Perceiver cross-attn + cross-view exchange (dim=5120 variants) |
| `models/wan_vae_bridge.py` | Wan-VAE loading + encode/decode with frame-wise bridging |
| `models/umt5_bridge.py` | umT5 loading + encoding with CPU offload support |
| `training/pose_mlp_wan.py` | Camera pose MLP (25 → 5120) |
| `training/forward_6cam_bev_wan.py` | Forward pass adapted to Wan2.1 (Flow Matching loss) |
| `training/train_6cam_bev_wan.py` | Training loop with FSDP for trainable params |
| `training/validate_6cam_bev_wan.py` | Validation: Euler sampler inference + VAE decode + 5-view preview |
| `training/configs/6cam_bev_wan.yaml` | Hyperparameters + paths |

### 6.2 Files to modify

| File | Change |
|---|---|
| `training/bev_encoder.py` | Add Wan-VAE aware normalization (Wan scaling ≠ CogVideoX scaling) |
| `training/frustum_sampler.py` | Output dim configurable: 1920 (CogVideoX) or 5120 (Wan) |
| `training/freeze.py` | Add Wan2.1 freeze policy (all 40 blocks frozen) |
| `training/dataset_6cam_bev.py` | No change (dataset is backbone-agnostic) |
| `training/build_6cam_lidar_cache.py` | No change |

### 6.3 Files to delete / deprecate

- `training/train_6cam_bev.py` (CogVideoX-based, kept as `_legacy` reference)
- `training/forward_6cam_bev.py` (same)

### 6.4 Dependencies to add

```txt
# requirements_wan.txt
diffusers>=0.32.0       # Wan2.1 support added in 0.32+
transformers>=4.47.0
# Wan2.1 specific (if not on PyPI, need from source)
wan-t2v                 # or pip install git+https://github.com/Wan-Video/Wan2.1
sentencepiece           # umT5 tokenizer
```

### 6.5 Checkpoint paths needed

```
checkpoints/
├── Wan2.1-T2V-14B/           [TO DOWNLOAD, ~28 GB]
│   ├── diffusion_pytorch_model/
│   ├── Wan2.1_VAE.pth
│   └── models_t5_umt5-xxl-enc-bf16.pth
├── Wan2.1-I2V-14B/           [optional, for I2V init]
```

Download size estimate: ~40 GB.

---

## 7. Migration Plan (from current CogVideoX BEV worktree)

### Phase 0: Preparation (1-2 days)

1. Download Wan2.1 14B checkpoints
2. Verify loading in isolation (text encode, VAE encode/decode, diffusion step)
3. Run Wan2.1 native T2V inference to confirm setup

### Phase 1: Decoder bridge (1 week)

1. Implement `WanTransformerWrapper` that exposes `forward(hidden_states, timestep, context, bev_tokens, pose_emb)` matching our BEV contract
2. Hook insertion points for perceiver cross-attn + cross-view exchange (no actual modules yet, just plumbing)
3. Verify: can run Wan2.1 forward on 16-ch noisy latents and get same-shape output

### Phase 2: BEV conditioning modules (1 week)

1. Rewrite `PerceiverCrossAttention` with `dim=5120` (copy CogVideoX version, scale dims)
2. Rewrite `CrossViewExchange` with `dim=5120`
3. Write `PoseMLP(25, 512, 5120)` trainable module
4. Write `BEVToWanProjector(C_bev=128, 5120)` linear layer
5. Write freeze policy for Wan2.1 backbone

### Phase 3: Forward pass (1 week)

1. `forward_6cam_bev_wan.py` with Flow Matching loss
2. VAE alignment (Wan-VAE scaling factor, temporal compression handling)
3. Test: one-step forward/backward on synthetic batch

### Phase 4: Training loop (1 week)

1. `train_6cam_bev_wan.py` with FSDP for trainable params, frozen Wan2.1 kept in bf16 replicated
2. Text encoder CPU offload (call umT5 once per batch, move embeddings to GPU, free umT5)
3. Gradient checkpointing on all WanBlocks
4. Smoke test on 1-GPU with batch=1

### Phase 5: Depth + Graph losses (1 week)

1. Add `BEVDepthHead` with LiDAR BEV GT
2. Real graph loss using decoded views (requires VAE decode in training — expensive)
3. Validate each loss isolated

### Phase 6: Scale-up (1-2 weeks)

1. 8-GPU smoke run
2. 16-GPU formal run, full training schedule
3. Compare preview quality vs CogVideoX BEV baseline at matched step count

**Total: 6-8 weeks to production training.**

---

## 8. Risks and Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Wan2.1 14B doesn't fit on H200 with 5-view batch | Medium | High | FSDP shard optimizer; reduce perceiver insertion points to every 4 blocks (halves trainable); reduce T to 4; reduce 5-view batching to 3-view grouping |
| umT5 memory overhead | Medium | Medium | CPU offload; precompute text embeddings for fixed prompts; share across batch |
| Wan-VAE and CogVideoX-VAE feature distributions mismatch breaks BEV encoder | High | Low | Retrain BEV encoder from scratch (it's already TRAINABLE; starts fresh) |
| Flow Matching loss less stable than DDIM early in training | Low | Medium | Warmup phase; start with λ_rgb=0.5 and ramp to 1.0 |
| 2.3B trainable params overfits to limited driving data | Medium | Medium | Stronger weight decay (0.2); use LoRA on perceiver layers instead of full FT (reduces trainable to ~50M); data augmentation |
| Wan2.1 frozen prior doesn't like driving-scene distribution | Low | Medium | Optionally unfreeze last 4 WanBlocks in a later fine-tune phase |
| Migration takes longer than CogVideoX debug | High | Medium | Keep CogVideoX worktree alive in parallel; only switch if CogVideoX baseline shows bottleneck in video quality |

---

## 9. Decision Gate

**When should we actually do this migration?**

Recommended gate: **after CogVideoX BEV baseline reaches visible convergence** and we can clearly identify whether the quality ceiling is:
- (a) the conditioning architecture (BEV / frustum / cross-view) → Wan2.1 won't help, fix the conditioning
- (b) the video prior quality → Wan2.1 will help, do the migration
- (c) the training data → neither backbone helps, curate better data

**Do not switch before diagnosing the bottleneck.** Switching prematurely mixes "better backbone" with "BEV design correctness" and makes ablation impossible.

---

## 10. Summary

| Item | Answer |
|---|---|
| Is backbone switch architecturally clean in BEV context? | Yes, much cleaner than in vanilla TC |
| What's preserved? | BEV encoder, dataset, LiDAR cache, frustum sampler (with dim change) |
| What's rewritten? | Decoder bridge, cross-attn modules (dim=5120), pose MLP, scheduler, VAE, text encoder |
| What's lost? | CogVideoX 30-block frozen prior; any "partial transfer value" from TrajectoryCrafter cross-attn weights |
| Engineering effort? | 6-8 weeks |
| Memory cost? | ~2-3x |
| Video quality ceiling? | Significantly higher (Wan2.1 14B > CogVideoX-Fun 5B) |
| Recommended timing? | After CogVideoX BEV baseline is validated and bottleneck is diagnosed |

**Position**: Well-motivated migration path, but **should not be the first move**. Sequence: validate BEV design on CogVideoX → identify ceiling → migrate backbone if ceiling is backbone-limited.
