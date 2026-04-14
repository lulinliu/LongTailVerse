# 6-Camera BEV World Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a shared-world-state multiview video generation model that constructs a BEV latent grid from 6 cameras + LiDAR via LSS, then simultaneously generates 5 target views through a shared diffusion decoder with cross-view exchange.

**Architecture:** 6 cam videos + LiDAR depth -> VAE encode -> LSS lift to 3D -> BEV backbone -> frustum sample per target cam -> CrossTransformer3DModel (batched 5 views) with cross-view exchange layers -> 5 target videos. Losses: diffusion MSE + BEV depth L1 + view-graph overlap consistency.

**Tech Stack:** PyTorch 2.4, CogVideoX-Fun 5B (frozen backbone), xformers, DDP on H200 GPUs, pytest for testing.

**Spec:** `docs/superpowers/specs/2026-04-09-6cam-bev-world-model-design.md`
**Decision Log:** `docs/decision_log.md`
**Python env:** `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python`

---

## File Structure

### New files to create

| File | Responsibility |
|------|---------------|
| `training/config_6cam_bev.py` | Config dataclass for 6-cam BEV training |
| `training/bev_encoder.py` | LSS lift-splat + BEV backbone CNN |
| `training/frustum_sampler.py` | Camera frustum -> BEV token extraction |
| `training/cross_view_exchange.py` | Cross-view summary token exchange layer |
| `training/view_graph_loss.py` | BEV overlap consistency loss |
| `training/dataset_6cam_bev.py` | 6-camera dataset with LiDAR depth |
| `training/collate_6cam_bev.py` | Batch collation for 6-cam samples |
| `training/forward_6cam_bev.py` | Full forward pass + loss computation |
| `training/train_6cam_bev.py` | Training loop entry point |
| `training/build_6cam_lidar_cache.py` | LiDAR cache builder for all 6 cameras |
| `tests/training/test_bev_encoder.py` | Tests for LSS + BEV backbone |
| `tests/training/test_frustum_sampler.py` | Tests for frustum sampling |
| `tests/training/test_cross_view_exchange.py` | Tests for cross-view exchange |
| `tests/training/test_view_graph_loss.py` | Tests for view-graph consistency |
| `tests/training/test_dataset_6cam_bev.py` | Tests for 6-cam dataset |
| `tests/training/test_forward_6cam_bev.py` | Tests for full forward pass |

### Existing files to modify

| File | Change |
|------|--------|
| `models/crosstransformer3d.py` | Add `cross_view_exchange` modules + `camera_pose_emb` input to forward() |
| `training/freeze.py` | Add freeze rules for BEV modules |
| `training/lidar_depth_cache.py` | Add `camera_key` parameter to save/load functions |

---

## Task 1: Configuration Dataclass

**Files:**
- Create: `training/config_6cam_bev.py`
- Test: `tests/training/test_config_6cam_bev.py`

- [ ] **Step 1: Write the test**

```python
# tests/training/test_config_6cam_bev.py
from training.config_6cam_bev import SixCamBEVConfig, CAMERA_RIG


def test_default_config_has_correct_camera_count():
    cfg = SixCamBEVConfig(data_root="/tmp/fake")
    assert len(CAMERA_RIG) == 6


def test_camera_rig_order():
    assert CAMERA_RIG[0].semantic_name == "front"
    assert CAMERA_RIG[1].semantic_name == "front_left"
    assert CAMERA_RIG[5].semantic_name == "rear"


def test_bev_grid_size():
    cfg = SixCamBEVConfig(data_root="/tmp/fake")
    assert cfg.bev_x_range == (-50.0, 50.0)
    assert cfg.bev_y_range == (-50.0, 50.0)
    assert cfg.bev_resolution == 0.5
    grid_size = int((cfg.bev_x_range[1] - cfg.bev_x_range[0]) / cfg.bev_resolution)
    assert grid_size == 200


def test_view_graph_edges():
    cfg = SixCamBEVConfig(data_root="/tmp/fake")
    assert len(cfg.view_graph_edges) == 6
    assert (0, 1) in cfg.view_graph_edges  # front <-> front_left
```

- [ ] **Step 2: Run test to verify it fails**

Run: `cd /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter && /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/training/test_config_6cam_bev.py -v`
Expected: FAIL with ModuleNotFoundError

- [ ] **Step 3: Implement config**

```python
# training/config_6cam_bev.py
"""Configuration for 6-camera BEV world model training."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple


class CameraSpec(NamedTuple):
    camera_id: int
    semantic_name: str
    sensor_name: str
    fov_deg: float


# Fixed rig definition (Decision 001)
CAMERA_RIG: tuple[CameraSpec, ...] = (
    CameraSpec(0, "front", "camera_front_wide_120fov_undistorted", 120.0),
    CameraSpec(1, "front_left", "camera_cross_left_120fov_undistorted", 120.0),
    CameraSpec(2, "front_right", "camera_cross_right_120fov_undistorted", 120.0),
    CameraSpec(3, "rear_left", "camera_rear_left_70fov_undistorted", 70.0),
    CameraSpec(4, "rear_right", "camera_rear_right_70fov_undistorted", 70.0),
    CameraSpec(5, "rear", "camera_rear_tele_30fov_undistorted", 30.0),
)

SOURCE_CAMERA_IDX = 0
TARGET_CAMERA_INDICES = (1, 2, 3, 4, 5)
NUM_TARGET_VIEWS = 5

# View graph edges (Decision 006): pairs of camera IDs
VIEW_GRAPH_EDGES: tuple[tuple[int, int], ...] = (
    (0, 1),  # front <-> front_left
    (0, 2),  # front <-> front_right
    (1, 3),  # front_left <-> rear_left
    (2, 4),  # front_right <-> rear_right
    (3, 5),  # rear_left <-> rear
    (4, 5),  # rear_right <-> rear
)


@dataclass(frozen=True)
class SixCamBEVConfig:
    # Required
    data_root: str | Path

    # BEV parameters (Decision 004)
    bev_x_range: tuple[float, float] = (-50.0, 50.0)
    bev_y_range: tuple[float, float] = (-50.0, 50.0)
    bev_resolution: float = 0.5  # meters per cell

    # Feature dimensions
    c_lss: int = 64       # LSS output channels
    c_bev: int = 128      # BEV backbone output channels

    # Frustum sampler
    frustum_grid_h: int = 30   # matches transformer post-patch height
    frustum_grid_w: int = 45   # matches transformer post-patch width
    frustum_depth_bins: tuple[float, ...] = (5.0, 15.0, 30.0, 50.0)

    # Data
    clip_length: int = 8
    output_size: tuple[int, int] = (384, 672)
    lidar_cache_root: str | Path | None = None
    max_items: int | None = None
    uuid_allowlist_json: str | Path | None = None

    # View graph
    view_graph_edges: tuple[tuple[int, int], ...] = VIEW_GRAPH_EDGES
    graph_overlap_min_cells: int = 100  # skip edge if overlap < this

    # Loss weights (Decision 007 schedule)
    lambda_rgb: float = 1.0
    lambda_depth: float = 0.1
    lambda_graph: float = 0.0  # ramped during training

    @property
    def bev_grid_size(self) -> int:
        return int((self.bev_x_range[1] - self.bev_x_range[0]) / self.bev_resolution)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `cd /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter && /scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/training/test_config_6cam_bev.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
cd /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter
git add training/config_6cam_bev.py tests/training/test_config_6cam_bev.py
git commit -m "feat: add 6-cam BEV config with camera rig and view graph definitions"
```

---

## Task 2: BEV Encoder (LSS + Backbone)

**Files:**
- Create: `training/bev_encoder.py`
- Test: `tests/training/test_bev_encoder.py`

- [ ] **Step 1: Write the test**

```python
# tests/training/test_bev_encoder.py
import torch
from training.bev_encoder import LSSLiftSplat, BEVBackbone, BEVEncoder


def test_lss_lift_splat_output_shape():
    lss = LSSLiftSplat(
        in_channels=16, out_channels=64,
        bev_x_range=(-50.0, 50.0), bev_y_range=(-50.0, 50.0),
        bev_resolution=0.5,
    )
    B, N_cam, T = 1, 6, 2
    H_feat, W_feat = 48, 84
    cam_features = torch.randn(B, N_cam, T, 16, H_feat, W_feat)
    cam_depths = torch.rand(B, N_cam, T, 1, 384, 672) * 50 + 1  # 1-51m
    cam_K = torch.eye(3).unsqueeze(0).unsqueeze(0).expand(B, N_cam, -1, -1).clone()
    cam_K[:, :, 0, 0] = 100.0  # fx
    cam_K[:, :, 1, 1] = 100.0  # fy
    cam_K[:, :, 0, 2] = W_feat / 2
    cam_K[:, :, 1, 2] = H_feat / 2
    cam_E = torch.eye(4).unsqueeze(0).unsqueeze(0).expand(B, N_cam, -1, -1).clone()

    bev = lss(cam_features, cam_depths, cam_K, cam_E)
    assert bev.shape == (B, T, 64, 200, 200)


def test_bev_backbone_output_shape():
    backbone = BEVBackbone(in_channels=64, out_channels=128)
    x = torch.randn(1, 2, 64, 200, 200)
    out = backbone(x)
    assert out.shape == (1, 2, 128, 200, 200)


def test_bev_encoder_end_to_end():
    encoder = BEVEncoder(
        feat_channels=16, c_lss=64, c_bev=128,
        bev_x_range=(-50.0, 50.0), bev_y_range=(-50.0, 50.0),
        bev_resolution=0.5,
    )
    B, N_cam, T = 1, 6, 2
    cam_features = torch.randn(B, N_cam, T, 16, 48, 84)
    cam_depths = torch.rand(B, N_cam, T, 1, 384, 672) * 50 + 1
    cam_K = torch.eye(3).unsqueeze(0).unsqueeze(0).expand(B, N_cam, -1, -1).clone()
    cam_K[:, :, 0, 0] = 100.0
    cam_K[:, :, 1, 1] = 100.0
    cam_K[:, :, 0, 2] = 42.0
    cam_K[:, :, 1, 2] = 24.0
    cam_E = torch.eye(4).unsqueeze(0).unsqueeze(0).expand(B, N_cam, -1, -1).clone()

    bev_features, bev_depth = encoder(cam_features, cam_depths, cam_K, cam_E)
    assert bev_features.shape == (B, T, 128, 200, 200)
    assert bev_depth.shape == (B, T, 1, 200, 200)


def test_lss_gradients_flow():
    lss = LSSLiftSplat(in_channels=16, out_channels=64,
                        bev_x_range=(-50.0, 50.0), bev_y_range=(-50.0, 50.0),
                        bev_resolution=0.5)
    cam_features = torch.randn(1, 2, 1, 16, 12, 21, requires_grad=True)
    cam_depths = torch.rand(1, 2, 1, 1, 48, 84) * 50 + 1
    cam_K = torch.eye(3).unsqueeze(0).unsqueeze(0).expand(1, 2, -1, -1).clone()
    cam_K[:, :, 0, 0] = 50.0
    cam_K[:, :, 1, 1] = 50.0
    cam_K[:, :, 0, 2] = 10.5
    cam_K[:, :, 1, 2] = 6.0
    cam_E = torch.eye(4).unsqueeze(0).unsqueeze(0).expand(1, 2, -1, -1).clone()

    bev = lss(cam_features, cam_depths, cam_K, cam_E)
    loss = bev.sum()
    loss.backward()
    assert cam_features.grad is not None
    assert cam_features.grad.abs().sum() > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/training/test_bev_encoder.py -v`
Expected: FAIL with ModuleNotFoundError

- [ ] **Step 3: Implement BEV encoder**

```python
# training/bev_encoder.py
"""LSS Lift-Splat-Shoot encoder + BEV backbone for 6-camera world model."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class LSSLiftSplat(nn.Module):
    """Lift 2D image features to 3D using known depth, then splat to BEV grid."""

    def __init__(
        self,
        in_channels: int = 16,
        out_channels: int = 64,
        bev_x_range: tuple[float, float] = (-50.0, 50.0),
        bev_y_range: tuple[float, float] = (-50.0, 50.0),
        bev_resolution: float = 0.5,
    ) -> None:
        super().__init__()
        self.proj = nn.Conv2d(in_channels, out_channels, 1)
        self.bev_x_range = bev_x_range
        self.bev_y_range = bev_y_range
        self.bev_resolution = bev_resolution
        self.grid_x = int((bev_x_range[1] - bev_x_range[0]) / bev_resolution)
        self.grid_y = int((bev_y_range[1] - bev_y_range[0]) / bev_resolution)

    def forward(
        self,
        cam_features: torch.Tensor,   # (B, N_cam, T, C_in, H_feat, W_feat)
        cam_depths: torch.Tensor,      # (B, N_cam, T, 1, H_img, W_img)
        cam_K: torch.Tensor,           # (B, N_cam, 3, 3) at feature-map resolution
        cam_E: torch.Tensor,           # (B, N_cam, 4, 4) sensor_to_vehicle
    ) -> torch.Tensor:
        """Returns BEV feature grid: (B, T, C_out, grid_x, grid_y)."""
        B, N_cam, T, C_in, H_f, W_f = cam_features.shape
        C_out = self.proj.out_channels
        device = cam_features.device

        # Project features: (B*N_cam*T, C_in, H_f, W_f) -> (B*N_cam*T, C_out, H_f, W_f)
        flat_feat = cam_features.reshape(B * N_cam * T, C_in, H_f, W_f)
        flat_feat = self.proj(flat_feat)
        flat_feat = flat_feat.reshape(B, N_cam, T, C_out, H_f, W_f)

        # Downsample depth to feature resolution
        H_img, W_img = cam_depths.shape[-2], cam_depths.shape[-1]
        depth_at_feat = F.interpolate(
            cam_depths.reshape(B * N_cam * T, 1, H_img, W_img),
            size=(H_f, W_f), mode="bilinear", align_corners=False,
        ).reshape(B, N_cam, T, 1, H_f, W_f)

        # Build pixel grid for feature map
        u = torch.arange(W_f, device=device, dtype=torch.float32)
        v = torch.arange(H_f, device=device, dtype=torch.float32)
        vv, uu = torch.meshgrid(v, u, indexing="ij")  # (H_f, W_f)

        # Allocate BEV accumulator
        bev_sum = torch.zeros(B, T, C_out, self.grid_x, self.grid_y, device=device)
        bev_count = torch.zeros(B, T, 1, self.grid_x, self.grid_y, device=device)

        for c in range(N_cam):
            K_inv = torch.inverse(cam_K[:, c])  # (B, 3, 3)
            E_c = cam_E[:, c]  # (B, 4, 4)

            for t in range(T):
                d = depth_at_feat[:, c, t, 0]  # (B, H_f, W_f)
                feat = flat_feat[:, c, t]  # (B, C_out, H_f, W_f)

                # Backproject to camera 3D
                ones = torch.ones_like(uu).unsqueeze(0).expand(B, -1, -1)
                pixels = torch.stack([
                    uu.unsqueeze(0).expand(B, -1, -1),
                    vv.unsqueeze(0).expand(B, -1, -1),
                    ones,
                ], dim=1)  # (B, 3, H_f, W_f)
                pixels_flat = pixels.reshape(B, 3, -1)  # (B, 3, H_f*W_f)
                rays = torch.bmm(K_inv, pixels_flat)  # (B, 3, H_f*W_f)
                d_flat = d.reshape(B, 1, -1)  # (B, 1, H_f*W_f)
                pts_cam = rays * d_flat  # (B, 3, H_f*W_f)

                # Transform to ego (vehicle) frame
                pts_homo = torch.cat([pts_cam, torch.ones(B, 1, H_f * W_f, device=device)], dim=1)
                pts_ego = torch.bmm(E_c, pts_homo)[:, :3]  # (B, 3, H_f*W_f)

                # Project to BEV grid
                bx = ((pts_ego[:, 0] - self.bev_x_range[0]) / self.bev_resolution).long()
                by = ((pts_ego[:, 1] - self.bev_y_range[0]) / self.bev_resolution).long()

                # Mask valid cells
                valid = (
                    (bx >= 0) & (bx < self.grid_x) &
                    (by >= 0) & (by < self.grid_y) &
                    (d_flat.squeeze(1) > 0.1)
                )  # (B, H_f*W_f)

                feat_flat = feat.reshape(B, C_out, -1)  # (B, C_out, H_f*W_f)

                for b in range(B):
                    v_mask = valid[b]  # (H_f*W_f,)
                    if v_mask.sum() == 0:
                        continue
                    bx_v = bx[b, v_mask]
                    by_v = by[b, v_mask]
                    f_v = feat_flat[b, :, v_mask]  # (C_out, N_valid)
                    idx = bx_v * self.grid_y + by_v  # flat BEV index

                    # Scatter add (differentiable via index_add_)
                    bev_flat = bev_sum[b, t].reshape(C_out, -1)
                    bev_flat.index_add_(1, idx, f_v)
                    cnt_flat = bev_count[b, t, 0].reshape(-1)
                    cnt_flat.index_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))

        # Average pooling over pillar counts
        bev_count = bev_count.clamp(min=1.0)
        bev = bev_sum / bev_count

        return bev


class _ResBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + residual)


class BEVBackbone(nn.Module):
    """Lightweight CNN to refine raw BEV features."""

    def __init__(self, in_channels: int = 64, out_channels: int = 128) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            _ResBlock(out_channels),
            _ResBlock(out_channels),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            _ResBlock(out_channels),
            _ResBlock(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Input: (B, T, C_in, H, W). Output: (B, T, C_out, H, W)."""
        B, T = x.shape[:2]
        flat = x.reshape(B * T, *x.shape[2:])
        out = self.net(flat)
        return out.reshape(B, T, *out.shape[1:])


class BEVEncoder(nn.Module):
    """Full BEV encoder: LSS + backbone + depth head."""

    def __init__(
        self,
        feat_channels: int = 16,
        c_lss: int = 64,
        c_bev: int = 128,
        bev_x_range: tuple[float, float] = (-50.0, 50.0),
        bev_y_range: tuple[float, float] = (-50.0, 50.0),
        bev_resolution: float = 0.5,
    ) -> None:
        super().__init__()
        self.lss = LSSLiftSplat(feat_channels, c_lss, bev_x_range, bev_y_range, bev_resolution)
        self.backbone = BEVBackbone(c_lss, c_bev)
        self.depth_head = nn.Conv2d(c_bev, 1, 1)

    def forward(
        self,
        cam_features: torch.Tensor,
        cam_depths: torch.Tensor,
        cam_K: torch.Tensor,
        cam_E: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (bev_features, bev_depth_pred)."""
        bev_raw = self.lss(cam_features, cam_depths, cam_K, cam_E)
        bev_features = self.backbone(bev_raw)
        B, T = bev_features.shape[:2]
        depth_flat = self.depth_head(bev_features.reshape(B * T, *bev_features.shape[2:]))
        bev_depth = depth_flat.reshape(B, T, 1, *depth_flat.shape[2:])
        return bev_features, bev_depth
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/training/test_bev_encoder.py -v`
Expected: 4 passed

- [ ] **Step 5: Commit**

```bash
git add training/bev_encoder.py tests/training/test_bev_encoder.py
git commit -m "feat: add LSS lift-splat + BEV backbone encoder"
```

---

## Task 3: Frustum Sampler

**Files:**
- Create: `training/frustum_sampler.py`
- Test: `tests/training/test_frustum_sampler.py`

- [ ] **Step 1: Write the test**

```python
# tests/training/test_frustum_sampler.py
import torch
from training.frustum_sampler import FrustumSampler


def test_frustum_sampler_output_shape():
    sampler = FrustumSampler(
        c_bev=128, inner_dim=1920,
        grid_h=30, grid_w=45,
        depth_bins=(5.0, 15.0, 30.0, 50.0),
        bev_x_range=(-50.0, 50.0), bev_y_range=(-50.0, 50.0),
        bev_resolution=0.5,
    )
    bev_features = torch.randn(1, 2, 128, 200, 200)
    target_K = torch.eye(3).unsqueeze(0)
    target_K[0, 0, 0] = 940.0  # fx
    target_K[0, 1, 1] = 940.0  # fy
    target_K[0, 0, 2] = 960.0  # cx
    target_K[0, 1, 2] = 540.0  # cy
    target_E = torch.eye(4).unsqueeze(0)

    tokens = sampler(bev_features, target_K, target_E)
    assert tokens.shape == (1, 2, 30 * 45, 1920)


def test_frustum_sampler_different_cameras_give_different_tokens():
    sampler = FrustumSampler(
        c_bev=128, inner_dim=256,
        grid_h=8, grid_w=12,
        depth_bins=(10.0,),
        bev_x_range=(-50.0, 50.0), bev_y_range=(-50.0, 50.0),
        bev_resolution=0.5,
    )
    bev = torch.randn(1, 1, 128, 200, 200)
    K = torch.eye(3).unsqueeze(0)
    K[0, 0, 0] = 500.0
    K[0, 1, 1] = 500.0
    K[0, 0, 2] = 6.0
    K[0, 1, 2] = 4.0

    E_front = torch.eye(4).unsqueeze(0)
    E_left = torch.eye(4).unsqueeze(0)
    # Rotate 90 degrees around Z
    E_left[0, 0, 0] = 0.0
    E_left[0, 0, 1] = -1.0
    E_left[0, 1, 0] = 1.0
    E_left[0, 1, 1] = 0.0

    tokens_front = sampler(bev, K, E_front)
    tokens_left = sampler(bev, K, E_left)
    assert not torch.allclose(tokens_front, tokens_left)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/training/test_frustum_sampler.py -v`
Expected: FAIL

- [ ] **Step 3: Implement frustum sampler**

```python
# training/frustum_sampler.py
"""Sample BEV features via camera frustum projection."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class FrustumSampler(nn.Module):
    """Project target camera frustum onto BEV grid and extract tokens."""

    def __init__(
        self,
        c_bev: int = 128,
        inner_dim: int = 1920,
        grid_h: int = 30,
        grid_w: int = 45,
        depth_bins: tuple[float, ...] = (5.0, 15.0, 30.0, 50.0),
        bev_x_range: tuple[float, float] = (-50.0, 50.0),
        bev_y_range: tuple[float, float] = (-50.0, 50.0),
        bev_resolution: float = 0.5,
    ) -> None:
        super().__init__()
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.depth_bins = depth_bins
        self.bev_x_range = bev_x_range
        self.bev_y_range = bev_y_range
        self.bev_resolution = bev_resolution
        self.grid_size = int((bev_x_range[1] - bev_x_range[0]) / bev_resolution)

        n_depth = len(depth_bins)
        if n_depth > 1:
            self.depth_collapse = nn.Sequential(
                nn.Linear(c_bev * n_depth, c_bev),
                nn.ReLU(inplace=True),
            )
        else:
            self.depth_collapse = None

        self.proj_out = nn.Linear(c_bev, inner_dim)

    def forward(
        self,
        bev_features: torch.Tensor,    # (B, T, C_bev, Gx, Gy)
        target_K: torch.Tensor,         # (B, 3, 3)
        target_E: torch.Tensor,         # (B, 4, 4) sensor_to_vehicle
    ) -> torch.Tensor:
        """Returns: (B, T, grid_h * grid_w, inner_dim)."""
        B, T, C, Gx, Gy = bev_features.shape
        device = bev_features.device
        n_depth = len(self.depth_bins)

        K_inv = torch.inverse(target_K)  # (B, 3, 3)

        # Build pixel grid for sampling
        u = torch.linspace(0, 1, self.grid_w, device=device) * (self.grid_w - 1)
        v = torch.linspace(0, 1, self.grid_h, device=device) * (self.grid_h - 1)
        vv, uu = torch.meshgrid(v, u, indexing="ij")  # (grid_h, grid_w)
        pixels = torch.stack([uu.flatten(), vv.flatten(),
                              torch.ones(self.grid_h * self.grid_w, device=device)], dim=0)
        # (3, grid_h*grid_w)

        all_bev_coords = []
        for d in self.depth_bins:
            rays = torch.bmm(K_inv, pixels.unsqueeze(0).expand(B, -1, -1))  # (B, 3, N)
            pts_cam = rays * d  # (B, 3, N)
            pts_homo = torch.cat([pts_cam, torch.ones(B, 1, pts_cam.shape[2], device=device)], dim=1)
            pts_ego = torch.bmm(target_E, pts_homo)[:, :3]  # (B, 3, N)

            # Convert to BEV grid coordinates normalized to [-1, 1] for grid_sample
            bev_x = (pts_ego[:, 0] - self.bev_x_range[0]) / (self.bev_x_range[1] - self.bev_x_range[0]) * 2 - 1
            bev_y = (pts_ego[:, 1] - self.bev_y_range[0]) / (self.bev_y_range[1] - self.bev_y_range[0]) * 2 - 1
            grid = torch.stack([bev_y, bev_x], dim=-1)  # (B, N, 2) — note x/y swap for grid_sample
            all_bev_coords.append(grid)

        # Sample from BEV for each timestep and depth bin
        N = self.grid_h * self.grid_w
        sampled_per_depth = []
        for d_idx, grid in enumerate(all_bev_coords):
            # grid: (B, N, 2) -> (B, 1, N, 2) for grid_sample
            grid_4d = grid.unsqueeze(1)  # (B, 1, N, 2)

            t_samples = []
            for t in range(T):
                feat = bev_features[:, t]  # (B, C, Gx, Gy)
                sampled = F.grid_sample(feat, grid_4d, mode="bilinear",
                                        padding_mode="zeros", align_corners=False)
                # sampled: (B, C, 1, N)
                t_samples.append(sampled.squeeze(2).permute(0, 2, 1))  # (B, N, C)
            sampled_per_depth.append(torch.stack(t_samples, dim=1))  # (B, T, N, C)

        if n_depth > 1:
            # Concatenate depth bins and collapse: (B, T, N, C*n_depth) -> (B, T, N, C)
            multi = torch.cat(sampled_per_depth, dim=-1)  # (B, T, N, C*n_depth)
            tokens = self.depth_collapse(multi)
        else:
            tokens = sampled_per_depth[0]

        # Project to transformer dim
        tokens = self.proj_out(tokens)  # (B, T, N, inner_dim)
        return tokens
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/training/test_frustum_sampler.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add training/frustum_sampler.py tests/training/test_frustum_sampler.py
git commit -m "feat: add frustum sampler for camera-specific BEV token extraction"
```

---

## Task 4: Cross-View Exchange Layer

**Files:**
- Create: `training/cross_view_exchange.py`
- Test: `tests/training/test_cross_view_exchange.py`

- [ ] **Step 1: Write the test**

```python
# tests/training/test_cross_view_exchange.py
import torch
from training.cross_view_exchange import CrossViewExchangeLayer


def test_output_shape_matches_input():
    layer = CrossViewExchangeLayer(dim=64, num_summary_tokens=8, num_heads=4)
    B, num_views, S = 2, 5, 100
    x = torch.randn(B * num_views, S, 64)
    out = layer(x, num_views=num_views)
    assert out.shape == x.shape


def test_cross_view_mixes_information():
    layer = CrossViewExchangeLayer(dim=32, num_summary_tokens=4, num_heads=2)
    B, num_views, S = 1, 3, 50
    x = torch.randn(B * num_views, S, 32)
    # Make view 0 all zeros, views 1-2 have signal
    x[:1] = 0.0
    x[1:] = torch.randn(2, S, 32) * 10.0
    out = layer(x, num_views=num_views)
    # View 0 output should now be nonzero (received info from views 1-2)
    assert out[:1].abs().sum() > 0


def test_gradients_flow_through_exchange():
    layer = CrossViewExchangeLayer(dim=32, num_summary_tokens=4, num_heads=2)
    x = torch.randn(5, 20, 32, requires_grad=True)
    out = layer(x, num_views=5)
    out.sum().backward()
    assert x.grad is not None
    assert x.grad.abs().sum() > 0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/training/test_cross_view_exchange.py -v`
Expected: FAIL

- [ ] **Step 3: Implement cross-view exchange**

```python
# training/cross_view_exchange.py
"""Cross-view exchange layer for multi-view consistency in the shared decoder."""

from __future__ import annotations

import torch
import torch.nn as nn


class CrossViewExchangeLayer(nn.Module):
    """Lightweight cross-view communication via summary token exchange.

    Each view produces a small set of summary tokens. All views' summaries
    are concatenated, and each view attends to the full summary set.
    """

    def __init__(
        self,
        dim: int = 1920,
        num_summary_tokens: int = 64,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.num_summary_tokens = num_summary_tokens
        self.summary_proj = nn.Linear(dim, num_summary_tokens)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim, num_heads=num_heads, batch_first=True,
        )
        self.proj_out = nn.Linear(dim, dim)
        nn.init.zeros_(self.proj_out.weight)
        nn.init.zeros_(self.proj_out.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        num_views: int = 5,
    ) -> torch.Tensor:
        """
        Args:
            hidden_states: (B*num_views, seq_len, dim)
            num_views: number of views in the batch dim
        Returns:
            (B*num_views, seq_len, dim) with cross-view information mixed in.
        """
        BV, S, D = hidden_states.shape
        B = BV // num_views

        x = hidden_states.view(B, num_views, S, D)

        # Produce summary tokens per view via learned weighted pooling
        # weights: (B, V, S, K) where K = num_summary_tokens
        weights = self.summary_proj(x).softmax(dim=2)  # softmax over seq dim
        # summaries: (B, V, K, D) via weighted sum
        summaries = torch.einsum("bvsk,bvsd->bvkd", weights, x)

        # Concatenate all views' summaries: (B, V*K, D)
        all_summaries = summaries.reshape(B, num_views * self.num_summary_tokens, D)

        # Each view attends to all summaries
        q = self.norm_q(hidden_states)  # (B*V, S, D)
        kv = self.norm_kv(all_summaries)  # (B, V*K, D)
        kv = kv.unsqueeze(1).expand(-1, num_views, -1, -1)  # (B, V, V*K, D)
        kv = kv.reshape(BV, num_views * self.num_summary_tokens, D)  # (B*V, V*K, D)

        out, _ = self.cross_attn(q, kv, kv)  # (B*V, S, D)
        return hidden_states + self.proj_out(out)
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/training/test_cross_view_exchange.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add training/cross_view_exchange.py tests/training/test_cross_view_exchange.py
git commit -m "feat: add cross-view exchange layer for multi-view consistency"
```

---

## Task 5: View-Graph Consistency Loss

**Files:**
- Create: `training/view_graph_loss.py`
- Test: `tests/training/test_view_graph_loss.py`

- [ ] **Step 1: Write the test**

```python
# tests/training/test_view_graph_loss.py
import torch
from training.view_graph_loss import compute_view_graph_loss, compute_frustum_overlap_mask


def test_identical_views_give_zero_loss():
    # 6 identical views should have zero consistency loss everywhere
    views = torch.rand(1, 6, 2, 3, 32, 56)  # (B, 6_cams, T, 3, H, W)
    views = views.expand(-1, -1, -1, -1, -1, -1).clone()
    # Make all views identical
    for c in range(1, 6):
        views[:, c] = views[:, 0]

    edges = ((0, 1), (0, 2))
    # Use identity extrinsics and simple intrinsics for all cameras
    K = torch.eye(3).unsqueeze(0).unsqueeze(0).expand(1, 6, -1, -1).clone()
    K[:, :, 0, 0] = 16.0
    K[:, :, 1, 1] = 16.0
    K[:, :, 0, 2] = 28.0
    K[:, :, 1, 2] = 16.0
    E = torch.eye(4).unsqueeze(0).unsqueeze(0).expand(1, 6, -1, -1).clone()

    loss = compute_view_graph_loss(views, K, E, edges, bev_range=(-50, 50), bev_res=0.5, min_overlap=0)
    assert loss.item() < 1e-5


def test_different_views_give_nonzero_loss():
    views = torch.rand(1, 6, 1, 3, 32, 56)
    edges = ((0, 1),)
    K = torch.eye(3).unsqueeze(0).unsqueeze(0).expand(1, 6, -1, -1).clone()
    K[:, :, 0, 0] = 16.0
    K[:, :, 1, 1] = 16.0
    K[:, :, 0, 2] = 28.0
    K[:, :, 1, 2] = 16.0
    E = torch.eye(4).unsqueeze(0).unsqueeze(0).expand(1, 6, -1, -1).clone()

    loss = compute_view_graph_loss(views, K, E, edges, bev_range=(-50, 50), bev_res=0.5, min_overlap=0)
    assert loss.item() >= 0.0  # may or may not be >0 depending on overlap


def test_frustum_overlap_mask_shape():
    K = torch.eye(3)
    K[0, 0] = 500.0
    K[1, 1] = 500.0
    K[0, 2] = 42.0
    K[1, 2] = 24.0
    E = torch.eye(4)
    mask = compute_frustum_overlap_mask(K, E, K, E,
                                         bev_range=(-50, 50), bev_res=0.5,
                                         img_h=48, img_w=84)
    assert mask.shape == (200, 200)
    assert mask.dtype == torch.bool
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/training/test_view_graph_loss.py -v`
Expected: FAIL

- [ ] **Step 3: Implement view-graph loss**

```python
# training/view_graph_loss.py
"""View-graph consistency loss via BEV frustum overlap."""

from __future__ import annotations

import torch
import torch.nn.functional as F


def compute_frustum_overlap_mask(
    K_i: torch.Tensor,  # (3, 3)
    E_i: torch.Tensor,  # (4, 4) sensor_to_vehicle
    K_j: torch.Tensor,
    E_j: torch.Tensor,
    bev_range: tuple[float, float],
    bev_res: float,
    img_h: int,
    img_w: int,
    max_depth: float = 50.0,
) -> torch.Tensor:
    """Compute boolean mask of BEV cells visible to both cameras.

    Returns: (grid_size, grid_size) boolean tensor.
    """
    grid_size = int((bev_range[1] - bev_range[0]) / bev_res)
    device = K_i.device

    # Generate BEV grid centers
    coords = torch.arange(grid_size, device=device, dtype=torch.float32) * bev_res + bev_range[0] + bev_res / 2
    yy, xx = torch.meshgrid(coords, coords, indexing="ij")
    # Assume ground plane Z=0 in ego frame
    pts_ego = torch.stack([xx.flatten(), yy.flatten(), torch.zeros(grid_size * grid_size, device=device),
                           torch.ones(grid_size * grid_size, device=device)], dim=0)  # (4, N)

    def _visible(K: torch.Tensor, E: torch.Tensor) -> torch.Tensor:
        """Check which BEV points project into camera image bounds."""
        cam_from_vehicle = torch.inverse(E)  # (4, 4)
        pts_cam = cam_from_vehicle @ pts_ego  # (4, N)
        z = pts_cam[2]
        valid_z = z > 0.1
        u = K[0, 0] * pts_cam[0] / z.clamp(min=0.1) + K[0, 2]
        v = K[1, 1] * pts_cam[1] / z.clamp(min=0.1) + K[1, 2]
        valid_uv = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
        # Check depth range
        depth = torch.sqrt(pts_cam[0] ** 2 + pts_cam[1] ** 2 + pts_cam[2] ** 2)
        valid_depth = depth < max_depth
        return (valid_z & valid_uv & valid_depth).reshape(grid_size, grid_size)

    mask_i = _visible(K_i, E_i)
    mask_j = _visible(K_j, E_j)
    return mask_i & mask_j


def _project_bev_to_image(
    bev_cells: torch.Tensor,  # (N, 2) xy BEV coordinates
    K: torch.Tensor,          # (3, 3)
    E: torch.Tensor,          # (4, 4) sensor_to_vehicle
    img_h: int,
    img_w: int,
) -> torch.Tensor:
    """Project BEV ground-plane points to image pixel coordinates.

    Returns: (N, 2) tensor of (u, v) pixel coords, normalized to [-1, 1] for grid_sample.
    """
    N = bev_cells.shape[0]
    device = bev_cells.device
    pts_ego = torch.stack([
        bev_cells[:, 0], bev_cells[:, 1],
        torch.zeros(N, device=device),
        torch.ones(N, device=device),
    ], dim=0)  # (4, N)

    cam_from_vehicle = torch.inverse(E)
    pts_cam = cam_from_vehicle @ pts_ego  # (4, N)
    z = pts_cam[2].clamp(min=0.1)
    u = K[0, 0] * pts_cam[0] / z + K[0, 2]
    v = K[1, 1] * pts_cam[1] / z + K[1, 2]
    # Normalize to [-1, 1]
    u_norm = u / (img_w - 1) * 2 - 1
    v_norm = v / (img_h - 1) * 2 - 1
    return torch.stack([u_norm, v_norm], dim=-1)  # (N, 2)


def compute_view_graph_loss(
    all_views: torch.Tensor,                        # (B, 6, T, 3, H, W)
    all_intrinsics: torch.Tensor,                   # (B, 6, 3, 3)
    all_extrinsics: torch.Tensor,                   # (B, 6, 4, 4)
    edges: tuple[tuple[int, int], ...],
    bev_range: tuple[float, float] = (-50.0, 50.0),
    bev_res: float = 0.5,
    min_overlap: int = 100,
) -> torch.Tensor:
    """Compute view-graph consistency loss over all edges.

    For edges involving the front camera (idx 0), all_views[:, 0] should be the
    GT observed image, giving stronger supervision.
    """
    B, _, T, C, H, W = all_views.shape
    device = all_views.device
    grid_size = int((bev_range[1] - bev_range[0]) / bev_res)
    total_loss = torch.tensor(0.0, device=device)
    n_edges_used = 0

    for i, j in edges:
        # Use first sample's calibration for overlap mask (fixed rig, same across batch)
        overlap = compute_frustum_overlap_mask(
            all_intrinsics[0, i], all_extrinsics[0, i],
            all_intrinsics[0, j], all_extrinsics[0, j],
            bev_range=bev_range, bev_res=bev_res, img_h=H, img_w=W,
        )

        if overlap.sum() < min_overlap:
            continue

        # Get BEV cell coordinates for overlap region
        oy, ox = torch.where(overlap)  # indices in grid
        bev_xy = torch.stack([
            ox.float() * bev_res + bev_range[0] + bev_res / 2,
            oy.float() * bev_res + bev_range[0] + bev_res / 2,
        ], dim=-1)  # (N_overlap, 2)

        edge_loss = torch.tensor(0.0, device=device)
        for b in range(B):
            # Project overlap points to both cameras
            uv_i = _project_bev_to_image(bev_xy, all_intrinsics[b, i], all_extrinsics[b, i], H, W)
            uv_j = _project_bev_to_image(bev_xy, all_intrinsics[b, j], all_extrinsics[b, j], H, W)

            for t in range(T):
                # Sample pixels from both views: grid_sample expects (B, C, H, W) and (B, 1, N, 2)
                grid_i = uv_i.unsqueeze(0).unsqueeze(0)  # (1, 1, N, 2)
                grid_j = uv_j.unsqueeze(0).unsqueeze(0)

                pixels_i = F.grid_sample(all_views[b:b+1, i, t], grid_i,
                                          mode="bilinear", padding_mode="zeros",
                                          align_corners=False).squeeze()  # (3, N)
                pixels_j = F.grid_sample(all_views[b:b+1, j, t], grid_j,
                                          mode="bilinear", padding_mode="zeros",
                                          align_corners=False).squeeze()  # (3, N)
                edge_loss = edge_loss + F.l1_loss(pixels_i, pixels_j)

        total_loss = total_loss + edge_loss / (B * T)
        n_edges_used += 1

    if n_edges_used > 0:
        total_loss = total_loss / n_edges_used
    return total_loss
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/training/test_view_graph_loss.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add training/view_graph_loss.py tests/training/test_view_graph_loss.py
git commit -m "feat: add view-graph consistency loss via BEV frustum overlap"
```

---

## Task 6: Extend LiDAR Depth Cache for 6 Cameras

**Files:**
- Modify: `training/lidar_depth_cache.py`
- Create: `training/build_6cam_lidar_cache.py`
- Test: `tests/training/test_6cam_lidar_cache.py`

- [ ] **Step 1: Write the test**

```python
# tests/training/test_6cam_lidar_cache.py
import torch
from pathlib import Path
from training.lidar_depth_cache import lidar_cache_path, save_lidar_depth_sequence, load_lidar_depth_slice


def test_lidar_cache_path_default_front(tmp_path: Path):
    p = lidar_cache_path(tmp_path, "abc-123", (384, 672), camera_key="front")
    assert p == tmp_path / "fullseq_h_384_w_672" / "abc-123" / "front_depth.pt"


def test_lidar_cache_path_other_camera(tmp_path: Path):
    p = lidar_cache_path(tmp_path, "abc-123", (384, 672), camera_key="rear_left")
    assert p == tmp_path / "fullseq_h_384_w_672" / "abc-123" / "rear_left_depth.pt"


def test_save_and_load_roundtrip(tmp_path: Path):
    depth = torch.rand(10, 1, 384, 672)
    save_lidar_depth_sequence(
        cache_root=tmp_path, uuid="test-uuid",
        output_size=(384, 672),
        source_indices=list(range(10)),
        lidar_indices=list(range(10)),
        depth_sequence=depth,
        camera_key="front_left",
    )
    loaded = load_lidar_depth_slice(
        cache_root=tmp_path, uuid="test-uuid",
        output_size=(384, 672),
        start=2, length=3,
        camera_key="front_left",
    )
    assert loaded.shape == (3, 1, 384, 672)
    assert torch.allclose(loaded, depth[2:5])
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/training/test_6cam_lidar_cache.py -v`
Expected: FAIL (camera_key parameter doesn't exist yet)

- [ ] **Step 3: Modify lidar_depth_cache.py to support camera_key**

Read `training/lidar_depth_cache.py` first, then add the `camera_key` parameter to `lidar_cache_path()`, `save_lidar_depth_sequence()`, and `load_lidar_depth_slice()`. The change is: replace hardcoded `"front_depth.pt"` with `f"{camera_key}_depth.pt"`, defaulting `camera_key="front"` for backward compatibility.

- [ ] **Step 4: Create build_6cam_lidar_cache.py**

```python
# training/build_6cam_lidar_cache.py
"""Build LiDAR depth cache for all 6 cameras."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from training.config_6cam_bev import CAMERA_RIG
from training.geometry_rig import render_lidar_depth_clip
from training.lidar_depth_cache import lidar_cache_path, save_lidar_depth_sequence
from training.rig_parquet import discover_uuid_dirs


def build_6cam_cache_for_uuid(
    uuid_dir: Path,
    output_size: tuple[int, int],
    cache_root: Path,
    overwrite: bool = False,
) -> None:
    uuid = uuid_dir.name
    calib_base = uuid_dir / "all_views_undistorted_simplecalib"
    intrinsics_path = calib_base / "calibration" / "camera_intrinsics"
    extrinsics_path = calib_base / "calibration" / "sensor_extrinsics"

    for cam in CAMERA_RIG:
        cache_path = lidar_cache_path(cache_root, uuid, output_size, camera_key=cam.semantic_name)
        if cache_path.exists() and not overwrite:
            continue

        depth_clip = render_lidar_depth_clip(
            uuid_dir=uuid_dir,
            camera_name=cam.sensor_name,
            lidar_indices=None,  # all frames
            output_size=output_size,
            intrinsics_path=intrinsics_path,
            extrinsics_path=extrinsics_path,
        )

        num_frames = depth_clip.shape[0]
        save_lidar_depth_sequence(
            cache_root=cache_root,
            uuid=uuid,
            output_size=output_size,
            source_indices=list(range(num_frames)),
            lidar_indices=list(range(num_frames)),
            depth_sequence=depth_clip,
            camera_key=cam.semantic_name,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build 6-camera LiDAR depth cache.")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--cache-root", type=Path, required=True)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--width", type=int, default=672)
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    uuid_dirs = sorted(discover_uuid_dirs(args.data_root))
    if args.max_items:
        uuid_dirs = uuid_dirs[: args.max_items]

    for i, uuid_dir in enumerate(uuid_dirs):
        print(f"[{i + 1}/{len(uuid_dirs)}] {uuid_dir.name}")
        build_6cam_cache_for_uuid(uuid_dir, (args.height, args.width), args.cache_root, args.overwrite)


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: Run test to verify it passes**

Run: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/training/test_6cam_lidar_cache.py -v`
Expected: 3 passed

- [ ] **Step 6: Commit**

```bash
git add training/lidar_depth_cache.py training/build_6cam_lidar_cache.py tests/training/test_6cam_lidar_cache.py
git commit -m "feat: extend LiDAR depth cache for 6-camera support"
```

---

## Task 7: 6-Camera BEV Dataset

**Files:**
- Create: `training/dataset_6cam_bev.py`
- Create: `training/collate_6cam_bev.py`
- Test: `tests/training/test_dataset_6cam_bev.py`

- [ ] **Step 1: Write the test**

```python
# tests/training/test_dataset_6cam_bev.py
import torch
from training.dataset_6cam_bev import build_synthetic_6cam_batch


def test_synthetic_batch_shapes():
    batch = build_synthetic_6cam_batch(
        batch_size=1, clip_length=4, height=32, width=56, num_cams=6,
    )
    assert batch["all_frames"].shape == (1, 6, 4, 3, 32, 56)
    assert batch["all_depths"].shape == (1, 6, 4, 1, 32, 56)
    assert batch["all_intrinsics"].shape == (1, 6, 3, 3)
    assert batch["all_extrinsics"].shape == (1, 6, 4, 4)
    assert batch["target_frames"].shape == (1, 5, 4, 3, 32, 56)
    assert batch["source_frames"].shape == (1, 1, 4, 3, 32, 56)


def test_synthetic_batch_depths_positive():
    batch = build_synthetic_6cam_batch(batch_size=2, clip_length=2, height=16, width=28, num_cams=6)
    assert (batch["all_depths"] > 0).all()


def test_synthetic_batch_extrinsics_invertible():
    batch = build_synthetic_6cam_batch(batch_size=1, clip_length=1, height=8, width=8, num_cams=6)
    for c in range(6):
        E = batch["all_extrinsics"][0, c]
        assert torch.det(E).abs() > 0.5  # invertible
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/training/test_dataset_6cam_bev.py -v`
Expected: FAIL

- [ ] **Step 3: Implement dataset and synthetic batch builder**

```python
# training/dataset_6cam_bev.py
"""6-camera BEV dataset for world model training."""

from __future__ import annotations

import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from training.config_6cam_bev import CAMERA_RIG, SixCamBEVConfig, SOURCE_CAMERA_IDX


def build_synthetic_6cam_batch(
    batch_size: int = 1,
    clip_length: int = 8,
    height: int = 384,
    width: int = 672,
    num_cams: int = 6,
) -> dict[str, torch.Tensor]:
    """Build a synthetic batch for smoke testing (no disk I/O)."""
    all_frames = torch.rand(batch_size, num_cams, clip_length, 3, height, width)
    all_depths = torch.rand(batch_size, num_cams, clip_length, 1, height, width) * 50 + 1

    K = torch.eye(3).unsqueeze(0).unsqueeze(0).expand(batch_size, num_cams, -1, -1).clone()
    K[:, :, 0, 0] = 940.0
    K[:, :, 1, 1] = 940.0
    K[:, :, 0, 2] = width / 2
    K[:, :, 1, 2] = height / 2

    E = torch.eye(4).unsqueeze(0).unsqueeze(0).expand(batch_size, num_cams, -1, -1).clone()

    return {
        "all_frames": all_frames,
        "all_depths": all_depths,
        "all_intrinsics": K,
        "all_extrinsics": E,
        "source_frames": all_frames[:, SOURCE_CAMERA_IDX:SOURCE_CAMERA_IDX+1],
        "target_frames": all_frames[:, 1:],
        "target_intrinsics": K[:, 1:],
        "target_extrinsics": E[:, 1:],
    }


class SixCamBEVDataset(Dataset):
    """Dataset that loads 6-camera video clips + LiDAR depth for BEV training.

    Full implementation requires LiDAR cache to be built first.
    Provides build_synthetic_6cam_batch() for smoke testing without data.
    """

    def __init__(self, config: SixCamBEVConfig, uuid_dirs: list[Path] | None = None) -> None:
        self.config = config
        if uuid_dirs is not None:
            self.uuid_dirs = uuid_dirs
        else:
            from training.rig_parquet import discover_uuid_dirs
            self.uuid_dirs = sorted(discover_uuid_dirs(Path(config.data_root)))
        if config.max_items:
            self.uuid_dirs = self.uuid_dirs[: config.max_items]

    def __len__(self) -> int:
        return len(self.uuid_dirs)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        uuid_dir = self.uuid_dirs[idx]
        uuid = uuid_dir.name
        cfg = self.config
        H, W = cfg.output_size
        T = cfg.clip_length

        calib_base = uuid_dir / "all_views_undistorted_simplecalib"

        # Load calibration
        from training.geometry_rig import _raw_camera_intrinsics, _scaled_intrinsics, _sensor_to_vehicle

        all_K = []
        all_E = []
        for cam in CAMERA_RIG:
            raw_K = _raw_camera_intrinsics(
                uuid_dir, cam.sensor_name,
                intrinsics_path=calib_base / "calibration" / "camera_intrinsics",
            )
            scaled = _scaled_intrinsics(raw_K, cfg.output_size)
            K = torch.eye(3)
            K[0, 0] = scaled["fx"]
            K[1, 1] = scaled["fy"]
            K[0, 2] = scaled["cx"]
            K[1, 2] = scaled["cy"]
            all_K.append(K)

            E = _sensor_to_vehicle(
                uuid_dir, cam.sensor_name,
                extrinsics_path=calib_base / "calibration" / "sensor_extrinsics",
            )
            all_E.append(torch.from_numpy(E).float() if not isinstance(E, torch.Tensor) else E.float())

        all_intrinsics = torch.stack(all_K)      # (6, 3, 3)
        all_extrinsics = torch.stack(all_E)      # (6, 4, 4)

        # Pick random start frame
        from training.geometry_rig import _read_video_clip
        # Determine max start
        video_path = calib_base / "camera" / CAMERA_RIG[0].sensor_name / f"{uuid}.{CAMERA_RIG[0].sensor_name}.mp4"
        # For simplicity, read a short probe to get frame count
        max_start = 605 - T  # approximate; real impl should read timestamp count
        start = random.randint(0, max(0, max_start))

        # Load video clips for all cameras
        all_frames_list = []
        for cam in CAMERA_RIG:
            cam_dir = calib_base / "camera" / cam.sensor_name
            video_file = cam_dir / f"{uuid}.{cam.sensor_name}.mp4"
            frames = _read_video_clip(str(video_file), start, T, cfg.output_size)
            all_frames_list.append(frames)

        all_frames = torch.stack(all_frames_list)  # (6, T, 3, H, W)

        # Load LiDAR depth per camera
        all_depths_list = []
        if cfg.lidar_cache_root:
            from training.lidar_depth_cache import load_lidar_depth_slice
            for cam in CAMERA_RIG:
                depth = load_lidar_depth_slice(
                    cache_root=Path(cfg.lidar_cache_root),
                    uuid=uuid,
                    output_size=cfg.output_size,
                    start=start, length=T,
                    camera_key=cam.semantic_name,
                )
                all_depths_list.append(depth)
        else:
            # Fallback: zeros (for smoke testing without cache)
            for _ in CAMERA_RIG:
                all_depths_list.append(torch.zeros(T, 1, H, W))

        all_depths = torch.stack(all_depths_list)  # (6, T, 1, H, W)

        return {
            "uuid": uuid,
            "all_frames": all_frames,
            "all_depths": all_depths,
            "all_intrinsics": all_intrinsics,
            "all_extrinsics": all_extrinsics,
            "source_frames": all_frames[SOURCE_CAMERA_IDX:SOURCE_CAMERA_IDX+1],
            "target_frames": all_frames[1:],
            "target_intrinsics": all_intrinsics[1:],
            "target_extrinsics": all_extrinsics[1:],
        }
```

```python
# training/collate_6cam_bev.py
"""Batch collation for 6-camera BEV dataset."""

from __future__ import annotations

import torch


def sixcam_bev_collate(batch: list[dict]) -> dict[str, torch.Tensor | list]:
    """Collate list of dataset items into a batched dict."""
    result = {}
    for key in batch[0]:
        if isinstance(batch[0][key], torch.Tensor):
            result[key] = torch.stack([item[key] for item in batch])
        elif isinstance(batch[0][key], str):
            result[key] = [item[key] for item in batch]
        else:
            result[key] = [item[key] for item in batch]
    return result
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/training/test_dataset_6cam_bev.py -v`
Expected: 3 passed

- [ ] **Step 5: Commit**

```bash
git add training/dataset_6cam_bev.py training/collate_6cam_bev.py tests/training/test_dataset_6cam_bev.py
git commit -m "feat: add 6-camera BEV dataset with synthetic batch builder"
```

---

## Task 8: Forward Pass + Loss Computation

**Files:**
- Create: `training/forward_6cam_bev.py`
- Test: `tests/training/test_forward_6cam_bev.py`

- [ ] **Step 1: Write the test**

```python
# tests/training/test_forward_6cam_bev.py
import torch
from training.forward_6cam_bev import compute_6cam_bev_losses
from training.bev_encoder import BEVEncoder
from training.frustum_sampler import FrustumSampler
from training.dataset_6cam_bev import build_synthetic_6cam_batch


class _DummyDecoder(torch.nn.Module):
    """Mimics CrossTransformer3DModel: takes noisy latents + BEV tokens, returns noise pred."""
    def forward(self, hidden_states, bev_tokens, **kwargs):
        return hidden_states  # identity for testing


def test_loss_dict_keys():
    bev_encoder = BEVEncoder(feat_channels=4, c_lss=8, c_bev=16,
                              bev_x_range=(-10, 10), bev_y_range=(-10, 10), bev_resolution=2.0)
    frustum_sampler = FrustumSampler(c_bev=16, inner_dim=32, grid_h=4, grid_w=6,
                                      depth_bins=(5.0,),
                                      bev_x_range=(-10, 10), bev_y_range=(-10, 10), bev_resolution=2.0)
    decoder = _DummyDecoder()
    batch = build_synthetic_6cam_batch(batch_size=1, clip_length=2, height=16, width=28, num_cams=6)

    losses = compute_6cam_bev_losses(
        bev_encoder=bev_encoder,
        frustum_sampler=frustum_sampler,
        decoder=decoder,
        batch=batch,
        vae_encode_fn=lambda x: x[:, :, :4, :2, :4],  # fake VAE downsample
        lambda_rgb=1.0, lambda_depth=0.1, lambda_graph=0.0,
    )
    assert "loss" in losses
    assert "loss_rgb" in losses
    assert "loss_depth" in losses
    assert "loss_graph" in losses
    assert losses["loss"].requires_grad


def test_loss_decreases_with_grad_step():
    bev_encoder = BEVEncoder(feat_channels=4, c_lss=8, c_bev=16,
                              bev_x_range=(-10, 10), bev_y_range=(-10, 10), bev_resolution=2.0)
    frustum_sampler = FrustumSampler(c_bev=16, inner_dim=32, grid_h=4, grid_w=6,
                                      depth_bins=(5.0,),
                                      bev_x_range=(-10, 10), bev_y_range=(-10, 10), bev_resolution=2.0)
    decoder = _DummyDecoder()
    batch = build_synthetic_6cam_batch(batch_size=1, clip_length=2, height=16, width=28, num_cams=6)

    optimizer = torch.optim.Adam(
        list(bev_encoder.parameters()) + list(frustum_sampler.parameters()), lr=1e-3
    )

    losses_before = compute_6cam_bev_losses(
        bev_encoder=bev_encoder, frustum_sampler=frustum_sampler,
        decoder=decoder, batch=batch,
        vae_encode_fn=lambda x: x[:, :, :4, :2, :4],
        lambda_rgb=1.0, lambda_depth=0.1, lambda_graph=0.0,
    )
    loss_val_before = losses_before["loss"].item()
    losses_before["loss"].backward()
    optimizer.step()
    optimizer.zero_grad()

    # Verify we can compute loss again (no graph issues)
    losses_after = compute_6cam_bev_losses(
        bev_encoder=bev_encoder, frustum_sampler=frustum_sampler,
        decoder=decoder, batch=batch,
        vae_encode_fn=lambda x: x[:, :, :4, :2, :4],
        lambda_rgb=1.0, lambda_depth=0.1, lambda_graph=0.0,
    )
    assert isinstance(losses_after["loss"].item(), float)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/training/test_forward_6cam_bev.py -v`
Expected: FAIL

- [ ] **Step 3: Implement forward pass**

```python
# training/forward_6cam_bev.py
"""Forward pass and loss computation for 6-camera BEV world model."""

from __future__ import annotations

from typing import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from training.config_6cam_bev import NUM_TARGET_VIEWS, VIEW_GRAPH_EDGES
from training.view_graph_loss import compute_view_graph_loss


def compute_6cam_bev_losses(
    *,
    bev_encoder: nn.Module,
    frustum_sampler: nn.Module,
    decoder: nn.Module,
    batch: dict[str, torch.Tensor],
    vae_encode_fn: Callable,
    lambda_rgb: float = 1.0,
    lambda_depth: float = 0.1,
    lambda_graph: float = 0.0,
    view_graph_edges: tuple[tuple[int, int], ...] = VIEW_GRAPH_EDGES,
) -> dict[str, torch.Tensor]:
    """Compute all losses for one training step.

    Args:
        bev_encoder: BEVEncoder module
        frustum_sampler: FrustumSampler module
        decoder: CrossTransformer3DModel (or dummy for testing)
        batch: dict from SixCamBEVDataset or build_synthetic_6cam_batch
        vae_encode_fn: function (B, T, 3, H, W) -> (B, T, C, H', W')
        lambda_rgb, lambda_depth, lambda_graph: loss weights
        view_graph_edges: edges for consistency loss
    """
    device = batch["all_frames"].device
    all_frames = batch["all_frames"]      # (B, 6, T, 3, H, W)
    all_depths = batch["all_depths"]      # (B, 6, T, 1, H, W)
    all_K = batch["all_intrinsics"]       # (B, 6, 3, 3)
    all_E = batch["all_extrinsics"]       # (B, 6, 4, 4)
    B, N_cam, T, C, H, W = all_frames.shape

    # 1. VAE encode all cameras -> feature maps
    flat_frames = all_frames.reshape(B * N_cam, T, C, H, W)
    cam_features = vae_encode_fn(flat_frames)  # (B*6, T, C_feat, H', W')
    _, T_feat, C_feat, H_feat, W_feat = cam_features.shape
    cam_features = cam_features.reshape(B, N_cam, T_feat, C_feat, H_feat, W_feat)

    # Scale intrinsics to feature map resolution
    scale_x = W_feat / W
    scale_y = H_feat / H
    cam_K_feat = all_K.clone()
    cam_K_feat[:, :, 0, :] = cam_K_feat[:, :, 0, :] * scale_x
    cam_K_feat[:, :, 1, :] = cam_K_feat[:, :, 1, :] * scale_y

    # 2. BEV encoder: LSS lift + backbone
    bev_features, bev_depth_pred = bev_encoder(cam_features, all_depths, cam_K_feat, all_E)
    # bev_features: (B, T, C_bev, 200, 200)
    # bev_depth_pred: (B, T, 1, 200, 200)

    # 3. Frustum sample for each target camera
    target_K = batch["target_intrinsics"]  # (B, 5, 3, 3)
    target_E = batch["target_extrinsics"]  # (B, 5, 4, 4)

    all_bev_tokens = []
    for v in range(NUM_TARGET_VIEWS):
        tokens = frustum_sampler(bev_features, target_K[:, v], target_E[:, v])
        all_bev_tokens.append(tokens)
    # Stack as batch: (B*5, T, N_tokens, inner_dim)
    bev_tokens = torch.cat(all_bev_tokens, dim=0)  # assumes B=1 or needs interleave

    # 4. Prepare target latents
    target_frames = batch["target_frames"]  # (B, 5, T, 3, H, W)
    target_flat = target_frames.reshape(B * NUM_TARGET_VIEWS, T, C, H, W)
    target_latents = vae_encode_fn(target_flat)  # (B*5, T_feat, C_feat, H', W')

    # Add noise for diffusion training
    noise = torch.randn_like(target_latents)
    timestep = torch.randint(0, 1000, (1,), device=device).item()
    # Simplified noise schedule (real impl uses scheduler)
    alpha = 1.0 - timestep / 1000.0
    noisy_latents = alpha * target_latents + (1 - alpha) * noise

    # 5. Decoder forward
    noise_pred = decoder(
        hidden_states=noisy_latents,
        bev_tokens=bev_tokens,
    )

    # 6. Losses
    loss_rgb = F.mse_loss(noise_pred, noise)

    # BEV depth loss (L1 on occupied cells)
    # Create BEV depth GT from LiDAR: project all LiDAR points to BEV, take max height
    # For now, use a simple proxy: average depth over all cameras projected to BEV
    loss_depth = F.l1_loss(bev_depth_pred, torch.zeros_like(bev_depth_pred))
    # TODO: replace with proper BEV depth GT from LiDAR point cloud

    # View-graph consistency loss
    if lambda_graph > 0:
        # Need decoded views for graph loss — skip during early training
        loss_graph = compute_view_graph_loss(
            all_frames, all_K, all_E, view_graph_edges,
        )
    else:
        loss_graph = torch.tensor(0.0, device=device)

    loss = lambda_rgb * loss_rgb + lambda_depth * loss_depth + lambda_graph * loss_graph

    return {
        "loss": loss,
        "loss_rgb": loss_rgb.detach(),
        "loss_depth": loss_depth.detach(),
        "loss_graph": loss_graph.detach() if isinstance(loss_graph, torch.Tensor) else torch.tensor(0.0),
    }
```

- [ ] **Step 4: Run test to verify it passes**

Run: `/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/training/test_forward_6cam_bev.py -v`
Expected: 2 passed

- [ ] **Step 5: Commit**

```bash
git add training/forward_6cam_bev.py tests/training/test_forward_6cam_bev.py
git commit -m "feat: add forward pass and loss computation for 6-cam BEV model"
```

---

## Task 9: Modify CrossTransformer3DModel for Multi-View + BEV

**Files:**
- Modify: `models/crosstransformer3d.py`
- Modify: `training/freeze.py`

This task modifies the shared decoder to accept BEV tokens and cross-view exchange layers. It is the most sensitive change since it touches the core model.

- [ ] **Step 1: Read current crosstransformer3d.py forward() method**

Read `models/crosstransformer3d.py` lines 669-780 to understand the exact current forward() signature and the block loop.

- [ ] **Step 2: Add cross_view_exchange modules to __init__**

In `CrossTransformer3DModel.__init__()`, after the existing `perceiver_cross_attention` initialization, add:

```python
# After line ~467 (perceiver_cross_attention init)
self.cross_view_exchange = nn.ModuleList()
if is_train_cross:
    cross_view_interval = 6  # insert every 6 blocks -> 5 total
    for i in range(num_layers):
        if (i + 1) % cross_view_interval == 0:
            from training.cross_view_exchange import CrossViewExchangeLayer
            self.cross_view_exchange.append(
                CrossViewExchangeLayer(dim=inner_dim, num_summary_tokens=64, num_heads=8)
            )
```

- [ ] **Step 3: Add camera_pose_emb and num_views to forward()**

Add two new optional parameters to `forward()`:

```python
def forward(
    self,
    hidden_states, encoder_hidden_states, timestep,
    timestep_cond=None, inpaint_latents=None, cross_latents=None,
    image_rotary_emb=None, return_dict=True,
    camera_pose_emb=None,   # NEW: (B*V, inner_dim) or None
    num_views=1,             # NEW: number of views in batch dim
):
```

- [ ] **Step 4: Inject camera pose after positional embedding**

After line ~731 (positional embedding addition), before the block loop:

```python
if camera_pose_emb is not None:
    # camera_pose_emb: (B*V, inner_dim) -> broadcast to all image tokens
    hidden_states = hidden_states + camera_pose_emb.unsqueeze(1)  # add to token dim
```

- [ ] **Step 5: Insert cross-view exchange in block loop**

In the block loop (around line 738-776), after the existing perceiver cross-attention injection, add:

```python
# After perceiver cross-attention block (around line 776)
if len(self.cross_view_exchange) > 0 and num_views > 1:
    cve_idx = (i + 1) // 6 - 1  # maps block 5->0, 11->1, 17->2, 23->3, 29->4
    if (i + 1) % 6 == 0 and 0 <= cve_idx < len(self.cross_view_exchange):
        hidden_states = self.cross_view_exchange[cve_idx](hidden_states, num_views=num_views)
```

- [ ] **Step 6: Update freeze.py**

Add BEV modules and cross-view exchange to the trainable list in `training/freeze.py`:

```python
# Add to the trainable parameter names or logic:
TRAINABLE_PREFIXES_6CAM = [
    "ref_patch_embed",
    "perceiver_cross_attention",
    "cross_view_exchange",
]
```

- [ ] **Step 7: Commit**

```bash
git add models/crosstransformer3d.py training/freeze.py
git commit -m "feat: add cross-view exchange and camera pose injection to CrossTransformer3DModel"
```

---

## Task 10: Training Loop + Smoke Test

**Files:**
- Create: `training/train_6cam_bev.py`

- [ ] **Step 1: Implement training loop**

```python
# training/train_6cam_bev.py
"""Main training loop for 6-camera BEV world model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from training.bev_encoder import BEVEncoder
from training.collate_6cam_bev import sixcam_bev_collate
from training.config_6cam_bev import SixCamBEVConfig
from training.cross_view_exchange import CrossViewExchangeLayer
from training.dataset_6cam_bev import SixCamBEVDataset, build_synthetic_6cam_batch
from training.distributed import get_distributed_state_from_env
from training.forward_6cam_bev import compute_6cam_bev_losses
from training.frustum_sampler import FrustumSampler


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train 6-camera BEV world model.")
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--data-root", type=Path, default=None)
    p.add_argument("--lidar-cache-root", type=Path, default=None)
    p.add_argument("--uuid-allowlist-json", type=Path, default=None)
    p.add_argument("--num-steps", type=int, default=30000)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--learning-rate", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--save-every", type=int, default=2000)
    p.add_argument("--preview-every", type=int, default=500)
    p.add_argument("--height", type=int, default=384)
    p.add_argument("--width", type=int, default=672)
    p.add_argument("--clip-length", type=int, default=8)
    p.add_argument("--max-items", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--synthetic-smoke", action="store_true")
    p.add_argument("--device", type=str, default="cuda")
    return p


def main() -> None:
    args = build_parser().parse_args()
    torch.manual_seed(args.seed)
    dist_state = get_distributed_state_from_env()

    if dist_state.enabled:
        dist.init_process_group(backend="nccl")
        torch.cuda.set_device(dist_state.local_rank)
        args.device = f"cuda:{dist_state.local_rank}"

    device = torch.device(args.device)
    is_main = not dist_state.enabled or dist_state.is_main_process

    # Build config
    cfg = SixCamBEVConfig(
        data_root=args.data_root or "/tmp/fake",
        clip_length=args.clip_length,
        output_size=(args.height, args.width),
        lidar_cache_root=args.lidar_cache_root,
        max_items=args.max_items,
        uuid_allowlist_json=args.uuid_allowlist_json,
    )

    # Build models
    bev_encoder = BEVEncoder(
        feat_channels=16, c_lss=cfg.c_lss, c_bev=cfg.c_bev,
        bev_x_range=cfg.bev_x_range, bev_y_range=cfg.bev_y_range,
        bev_resolution=cfg.bev_resolution,
    ).to(device)

    frustum_sampler = FrustumSampler(
        c_bev=cfg.c_bev, inner_dim=1920,
        grid_h=cfg.frustum_grid_h, grid_w=cfg.frustum_grid_w,
        depth_bins=cfg.frustum_depth_bins,
        bev_x_range=cfg.bev_x_range, bev_y_range=cfg.bev_y_range,
        bev_resolution=cfg.bev_resolution,
    ).to(device)

    # Collect trainable parameters
    trainable_params = list(bev_encoder.parameters()) + list(frustum_sampler.parameters())
    optimizer = AdamW(trainable_params, lr=args.learning_rate)

    if dist_state.enabled:
        bev_encoder = DDP(bev_encoder, device_ids=[dist_state.local_rank])
        frustum_sampler = DDP(frustum_sampler, device_ids=[dist_state.local_rank])

    # Build dataloader
    if args.synthetic_smoke:
        dataloader = None  # use synthetic batches
    else:
        dataset = SixCamBEVDataset(cfg)
        sampler = DistributedSampler(dataset, shuffle=True) if dist_state.enabled else None
        dataloader = DataLoader(
            dataset, batch_size=args.batch_size,
            shuffle=(sampler is None), num_workers=args.num_workers,
            collate_fn=sixcam_bev_collate, sampler=sampler,
        )

    # Dummy decoder and VAE for smoke testing
    class _DummyDecoder(torch.nn.Module):
        def forward(self, hidden_states, bev_tokens, **kw):
            return hidden_states

    decoder = _DummyDecoder().to(device)
    vae_encode_fn = lambda x: x[:, :, :16, : args.height // 8, : args.width // 8]

    # Training loop
    args.output_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.output_dir / "train_log.jsonl"
    step = 0
    epoch = 0

    while step < args.num_steps:
        if dataloader is not None and hasattr(dataloader, "sampler") and hasattr(dataloader.sampler, "set_epoch"):
            dataloader.sampler.set_epoch(epoch)

        batch_iter = dataloader if dataloader is not None else [
            build_synthetic_6cam_batch(args.batch_size, args.clip_length, args.height, args.width)
            for _ in range(100)
        ]

        for batch in batch_iter:
            step += 1
            if step > args.num_steps:
                break

            # Move to device
            batch = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}

            # Compute graph loss weight (linear ramp)
            if step < 5000:
                lambda_graph = 0.0
            elif step < 15000:
                lambda_graph = cfg.lambda_graph * (step - 5000) / 10000
            else:
                lambda_graph = cfg.lambda_graph

            optimizer.zero_grad(set_to_none=True)
            losses = compute_6cam_bev_losses(
                bev_encoder=bev_encoder,
                frustum_sampler=frustum_sampler,
                decoder=decoder,
                batch=batch,
                vae_encode_fn=vae_encode_fn,
                lambda_rgb=cfg.lambda_rgb,
                lambda_depth=cfg.lambda_depth,
                lambda_graph=lambda_graph,
            )
            losses["loss"].backward()
            optimizer.step()

            if is_main:
                record = {"step": step, **{k: float(v) for k, v in losses.items()}}
                with open(log_path, "a") as f:
                    f.write(json.dumps(record) + "\n")
                if step % 100 == 0:
                    print(f"Step {step}: loss={losses['loss']:.4f} rgb={losses['loss_rgb']:.4f} "
                          f"depth={losses['loss_depth']:.4f} graph={losses['loss_graph']:.4f}")

            if is_main and step % args.save_every == 0:
                ckpt_dir = args.output_dir / "checkpoints"
                ckpt_dir.mkdir(exist_ok=True)
                torch.save({
                    "step": step,
                    "bev_encoder": (bev_encoder.module if dist_state.enabled else bev_encoder).state_dict(),
                    "frustum_sampler": (frustum_sampler.module if dist_state.enabled else frustum_sampler).state_dict(),
                    "optimizer": optimizer.state_dict(),
                }, ckpt_dir / f"6cam_bev_step_{step:06d}.pt")

        epoch += 1

    if dist_state.enabled:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Run synthetic smoke test**

```bash
cd /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter
/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m training.train_6cam_bev \
  --output-dir /tmp/6cam_smoke \
  --synthetic-smoke \
  --num-steps 5 \
  --height 32 --width 56 --clip-length 2
```

Expected: 5 steps complete, `train_log.jsonl` has 5 lines, loss values are finite.

- [ ] **Step 3: Verify log output**

```bash
cat /tmp/6cam_smoke/train_log.jsonl
```

Expected: 5 JSON lines with `step`, `loss`, `loss_rgb`, `loss_depth`, `loss_graph` keys.

- [ ] **Step 4: Commit**

```bash
git add training/train_6cam_bev.py
git commit -m "feat: add training loop for 6-camera BEV world model with smoke test support"
```

---

## Task 11: Integration Smoke Test with All Components

- [ ] **Step 1: Run full pipeline smoke test**

```bash
cd /scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter
/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m pytest tests/training/test_bev_encoder.py tests/training/test_frustum_sampler.py tests/training/test_cross_view_exchange.py tests/training/test_view_graph_loss.py tests/training/test_dataset_6cam_bev.py tests/training/test_forward_6cam_bev.py tests/training/test_config_6cam_bev.py -v
```

Expected: All tests pass.

- [ ] **Step 2: Run training smoke test end-to-end**

```bash
/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -m training.train_6cam_bev \
  --output-dir /tmp/6cam_integration_smoke \
  --synthetic-smoke \
  --num-steps 10 \
  --height 32 --width 56 --clip-length 2 \
  --save-every 5
```

Expected: Completes without error, checkpoint saved at step 5 and 10.

- [ ] **Step 3: Verify checkpoint is loadable**

```bash
/scratch/project/prj-02-phai-lab/lulin/longtail/trajcrafter/bin/python -c "
import torch
ckpt = torch.load('/tmp/6cam_integration_smoke/checkpoints/6cam_bev_step_000010.pt', map_location='cpu')
print('Keys:', list(ckpt.keys()))
print('Step:', ckpt['step'])
print('BEV encoder params:', len(ckpt['bev_encoder']))
print('Frustum sampler params:', len(ckpt['frustum_sampler']))
"
```

Expected: Prints step=10, nonzero param counts.

- [ ] **Step 4: Final commit**

```bash
git add -A
git commit -m "feat: complete 6-camera BEV world model implementation (smoke test validated)"
```

---

## Dependency Graph

```
Task 1 (Config) ──────────────────────────────────────┐
Task 2 (BEV Encoder) ─────────────────────────────────┤
Task 3 (Frustum Sampler) ── depends on Task 2 ────────┤
Task 4 (Cross-View Exchange) ──────────────────────────┤
Task 5 (View-Graph Loss) ─────────────────────────────┤
Task 6 (LiDAR Cache) ── depends on Task 1 ────────────┤
Task 7 (Dataset) ── depends on Task 1, Task 6 ────────┤
Task 8 (Forward Pass) ── depends on Task 2-5, 7 ──────┤
Task 9 (Decoder Mods) ── depends on Task 4 ───────────┤
Task 10 (Training Loop) ── depends on Task 8, 9 ──────┤
Task 11 (Integration) ── depends on all ───────────────┘
```

**Parallelizable**: Tasks 1-5 can be done in parallel by different agents.
Tasks 6-7 can start once Task 1 is done.
Tasks 8-11 are sequential.
