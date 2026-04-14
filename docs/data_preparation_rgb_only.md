# Data Preparation: RGB-Only Baseline (8,299 UUIDs)

## 1. What Needs To Be Done

只有**一件事**需要离线准备：为 8,299 个 UUID 构建 DepthCrafter depth cache。

其余所有数据（视频帧、intrinsics、extrinsics、warp）**不需要任何预处理**，在训练时在线计算。

```需要做的：
  ✅  DepthCrafter cache (384x672, fp16)     ← 唯一的离线步骤

不需要做的：
  ❌  视频转码/裁剪            → 在线 read_video_clip() + F.interpolate
  ❌  修改 intrinsics 文件     → 代码在线按分辨率自动缩放
  ❌  修改 extrinsics 文件     → 物理量，与分辨率无关
  ❌  预计算 warp              → 在线 build_warp_and_mask()
  ❌  提取 VAE latent          → 在线 VAE encode
  ❌  生成 caption             → 训练时用固定 prompt template
```

---

## 2. 为什么 Intrinsics / Extrinsics 不需要动

### Extrinsics（外参）

外参是物理量：相机在车身坐标系中的 **位置 (x, y, z)** 和 **朝向 (qx, qy, qz, qw)**。

```
sensor_extrinsics.parquet:
  sensor_name | x | y | z | qx | qy | qz | qw
```

跟图像分辨率**完全无关**。不管你的图是 1920x1080 还是 384x672，相机的物理位置不变。

代码里直接读取，不做缩放：

```python
# geometry_rig.py:83-90
def _sensor_to_vehicle(uuid_dir, sensor_name, ...):
    row = lookup(extrinsics_table, sensor_name)
    transform[:3, :3] = quat_to_rot(row.qx, row.qy, row.qz, row.qw)
    transform[:3, 3] = [row.x, row.y, row.z]
    return transform  # 4x4 矩阵，与分辨率无关
```

### Intrinsics（内参）

内参（fx, fy, cx, cy）确实跟分辨率有关。但代码**在运行时自动按目标分辨率缩放**：

```python
# geometry_rig.py:93-124
def _raw_camera_intrinsics(uuid_dir, camera_name):
    # 从 parquet 读原始内参（对应原始分辨率 1920x1080）
    return {"width": 1920, "height": 1080, "fx": ..., "fy": ..., "cx": ..., "cy": ...}

def _scaled_intrinsics(raw, output_size):
    # 按目标分辨率等比缩放
    scale_x = output_size[1] / raw["width"]   # e.g. 672 / 1920
    scale_y = output_size[0] / raw["height"]   # e.g. 384 / 1080
    return {
        "fx": raw["fx"] * scale_x,
        "fy": raw["fy"] * scale_y,
        "cx": raw["cx"] * scale_x,
        "cy": raw["cy"] * scale_y,
    }
```

所以无论 geometry_size 是 576x1024 还是 384x672，内参都会自动缩放到对应分辨率。**不需要手动修改 parquet 文件。**

### Warp 计算

Warp（source → target 视角变换）在训练时在线算，流程：

```
1. 读 depth cache (384x672)
2. _scaled_intrinsics(raw_intrinsics, geometry_size=(384,672))  ← 自动缩放
3. _sensor_to_vehicle(source_camera)                            ← 不受分辨率影响
4. _sensor_to_vehicle(target_camera)                            ← 不受分辨率影响
5. backproject depth → 3D points (用缩放后的 source intrinsics)
6. transform 3D → target camera frame (用 extrinsics)
7. project → target image (用缩放后的 target intrinsics)
8. scatter → warp_render (384x672)
```

全部在线完成，每个 step ~几十 ms。

---

## 3. DepthCrafter Cache 构建

### 3.1 目标参数

| 参数 | 值 | 理由 |
|---|---|---|
| resolution | **384 x 672** | = 训练 output_size，免 resize |
| 存储精度 | **float16** | depth 是 prior 不是 GT，fp16 足够 |
| UUID 数量 | 8,299 | 全量 |
| 每 UUID 帧数 | ~605 | 全序列 |

### 3.2 Cache 输出格式

每个 UUID 生成一个文件：

```
{cache_root}/fullseq_h_384_w_672/{uuid}/front_depth.pt
```

文件内容（torch.save dict）：

```python
{
    "uuid": str,                           # UUID
    "output_size": (384, 672),             # 分辨率
    "source_indices": [0, 1, 2, ..., 604], # 帧索引
    "depth_sequence": Tensor,              # shape: [605, 1, 384, 672], dtype: float16
}
```

### 3.3 存储估算

```
每个 UUID:
  605 frames × 1 channel × 384 × 672 × 2 bytes (fp16)
  = 605 × 258,048 × 2
  = 312,238,080 bytes
  ≈ 0.29 GB

全部 8,299 UUID:
  8,299 × 0.29 GB ≈ 2.4 TB
```

### 3.4 需要的代码改动

当前 `depthcrafter_cache.py` 硬编码存 float32：

```python
# 当前代码 (depthcrafter_cache.py:62)
"depth_sequence": depth_sequence.detach().cpu().float(),  # ← fp32
```

需要改为支持 fp16 存储：

```python
# 改后
"depth_sequence": depth_sequence.detach().cpu().half(),   # ← fp16
```

加载端也需要兼容（当前代码 `.float()` 会自动 upcast，不需要改）：

```python
# 加载时 (depthcrafter_cache.py:93, 123)
depth_sequence = payload["depth_sequence"].float()  # fp16 自动转 fp32 ← 已经兼容
```

### 3.5 构建命令

```bash
# 单 GPU（测试用）
python -m training.build_depthcrafter_cache \
  --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid \
  --cache-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/depthcrafter_cache_384x672 \
  --height 384 --width 672 \
  --depth-inference-steps 5 \
  --max-items 5
```

```bash
# 全量（建议用 sbatch 并行）
python -m training.build_depthcrafter_cache \
  --data-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/by_uuid \
  --cache-root /scratch/project/prj-02-phai-lab/lulin/longtail/data_ft/depthcrafter_cache_384x672 \
  --height 384 --width 672 \
  --depth-inference-steps 5
```

### 3.6 并行加速

当前脚本是单 GPU 串行。8,299 UUID × 2.5 min = ~346 GPU-hours。

并行策略：按 UUID 分片，每个 GPU 跑一部分。可以用 `--uuid-allowlist-json` 传入不同的 UUID 子集。

```bash
# 分 N 个 job，每个 job 处理 8299/N 个 UUID
# Job k 的 allowlist: uuids[k*chunk : (k+1)*chunk]

# 例：16 个 GPU，每个处理 ~519 个 UUID ≈ 22 小时
```

或者写一个简单的 wrapper 用 `--max-items` + 排序跳过已有 cache（脚本已支持 `overwrite=False` 跳过已存在的）。

### 3.7 计算时间

| 并行 GPU 数 | 估计墙钟时间 |
|---|---|
| 1 | 14.4 天 |
| 8 | 1.8 天 |
| 16 | 22 小时 |
| 32 | 11 小时 |

注意：384x672 比 576x1024 的推理速度会略快（latent 更小），实际时间可能比上面略短。

---

## 4. 训练时的分辨率配置

### geometry_size = output_size = 384x672

设置 `--geometry-height` 和 `--geometry-width` 为 **不传**（默认 None）：

```bash
torchrun ... -m training.train_stage1 \
  --height 384 --width 672 \
  # 不传 --geometry-height / --geometry-width → 自动 = output_size
  --prior-mode depthcrafter \
  --depthcrafter-cache-root .../depthcrafter_cache_384x672 \
  ...
```

这样 dataset 里的逻辑是：

```python
# dataset_rig_stage1.py:45-46
def _geometry_size(self):
    return self.config.geometry_size or self.config.output_size
    # geometry_size=None → 返回 output_size=(384,672)
```

因为 geometry_size == output_size，所有 resize 分支被跳过：

```python
# dataset_rig_stage1.py:111-112
if geometry_size == self.config.output_size:
    source_frames_geometry = source_frames  # ← 不需要重复读帧

# dataset_rig_stage1.py:134-149
if geometry_size != self.config.output_size:
    # resize warp/depth → 跳过
else:
    source_depth = source_depth_geometry  # ← 直接用，无 resize
```

**效果**：每个 sample 的 I/O 和计算都减少（不需要读两份分辨率的帧，不需要 resize warp）。

---

## 5. 端到端数据流（训练时）

```
                    已有数据（磁盘）                     训练时在线计算
                    ──────────────                     ──────────────

parquet 文件 ──────→ _raw_camera_intrinsics() ──→ _scaled_intrinsics(384x672) ─┐
(原始分辨率)                                                                    │
                                                                               │
parquet 文件 ──────→ _sensor_to_vehicle()                                      │
(物理量，不缩放)         │                                                      │
                        ├── source_to_vehicle (4x4)                            │
                        └── target_to_vehicle (4x4)                            │
                              │                                                │
                              ▼                                                │
                    target_from_source = inv(T_tgt) @ T_src                    │
                              │                                                │
                              │     DepthCrafter cache ──→ depth[start:start+8]│
                              │     (384x672, fp16→fp32)        │              │
                              │                                 │              │
                              ▼                                 ▼              ▼
source.mp4 ──→ read_video_clip(384x672) ──→ build_warp_and_mask(intrinsics, extrinsics, depth)
                     │                              │
                     │                         warp_render (384x672)
                     │                         warp_mask   (384x672)
                     │                              │
target.mp4 ──→ read_video_clip(384x672)             │
                     │                              │
                     ▼                              ▼
              ┌──────────────────────────────────────────┐
              │  CogVideoX Diffusion Model (384x672)     │
              │  VAE encode (online)                     │
              │  Noise prediction loss                   │
              └──────────────────────────────────────────┘
```

---

## 6. Checklist

```
Phase 0: 代码改动（10 分钟）
  [ ] depthcrafter_cache.py: save 时用 .half() 替换 .float()
  [ ] train_stage1.py: shuffle=False → shuffle=True
  [ ] 验证：用现有 135 UUID 的 576x1024 cache 跑 smoke test（确认训练流程 OK）

Phase 1: Depth Cache 构建（1-2 天）
  [ ] 单 UUID smoke test：跑 1 个 UUID 验证 384x672 + fp16 cache 正确
  [ ] 并行构建：8,299 UUID，16-32 GPU 并行
  [ ] 验证：随机抽查几个 cache 文件，确认 shape=[605,1,384,672] dtype=float16

Phase 2: 训练（1-3 天）
  [ ] 用新 cache 跑 smoke test（2 steps, 2 UUIDs）
  [ ] 正式训练：8 GPU, 20K steps
  [ ] 监控 loss + preview
```

---

## 7. 常见问题

### Q: 384x672 的 DepthCrafter 深度质量会比 576x1024 差很多吗？

不会差很多。DepthCrafter 基于 SVD，内部 VAE 把输入降到 latent space（8x 下采样）。384x672 的 latent 是 48x84，576x1024 的 latent 是 72x128。两者都在 DepthCrafter UNet 的合理工作范围内（sample_size=96）。

更重要的是：depth 在这个 pipeline 里是一个 **rough prior**，用于生成 warp render。warp render 本身就有大量空洞和伪影，diffusion model 的工作就是修复这些问题。depth 精度对最终结果的影响是二阶的。

### Q: 如果以后想回到 576x1024 怎么办？

重新跑一遍 cache 就行。代码按 `fullseq_h_{H}_w_{W}` 子目录组织，不同分辨率的 cache 可以共存。训练时通过 `--geometry-height --geometry-width` 选择。

### Q: 为什么不直接在训练时在线跑 DepthCrafter？

一个 UUID（605 帧）需要 ~2.5 分钟 DepthCrafter 推理。如果在线做，每个 training step 都要等 2.5 分钟深度估计，完全不可行。所以必须离线 cache。

### Q: 存储空间不够 2.4 TB 怎么办？

两个 fallback：
1. 降到 288x512 + fp16 → 1.3 TB
2. 只 cache 一部分 UUID（比如 4,000 个 → 1.2 TB），先训练看效果
