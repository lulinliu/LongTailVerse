# Decision Log: 6-Cam World Model

记录设计过程中的关键分支决策，确保每个选择和备选方案都可追溯。

---

## Decision 001 — 相机选择 (2026-04-09)

**问题**: 数据集有 7 个 undistorted 相机，6cam plan 需要选 6 个。

**选项**:
- A: front_wide + cross_left + cross_right + rear_left + rear_right + rear_tele ✅ **选定**
- B: 全部 7 个相机
- C: 自定义子集

**决定**: 选项 A — 去掉 front_tele（30° 长焦与 front_wide 120° 高度重叠，信息冗余），用 rear_tele 作为 rear 视角覆盖正后方。

**最终 6 相机 rig**:

| ID | 相机名 | 原始传感器名 | FoV | 角色 |
|---|---|---|---|---|
| 0 | front | camera_front_wide_120fov_undistorted | 120° | source（训练+推理） |
| 1 | front_left | camera_cross_left_120fov_undistorted | 120° | target |
| 2 | front_right | camera_cross_right_120fov_undistorted | 120° | target |
| 3 | rear_left | camera_rear_left_70fov_undistorted | 70° | target |
| 4 | rear_right | camera_rear_right_70fov_undistorted | 70° | target |
| 5 | rear | camera_rear_tele_30fov_undistorted | 30° | target |

---

## Decision 002 — Teacher-Student 分阶段策略 (2026-04-09)

**问题**: 是否在第一阶段就同时实现 Teacher + Student 两个分支？

**选项**:
- A: **完整 Teacher-Student（原 6cam plan）** — 两个独立 world state encoder，Teacher 用 6 cam + LiDAR → z_t^full，Student 用 front_wide only → z_t^mono，通过 distillation loss 对齐。优势：一步到位，test-time 只需一个相机。劣势：复杂度高，两个分支同时调试。
- B: **先只做 Teacher** — 先用全部 6 cam + LiDAR 训练 shared world state + shared decoder，验证核心假设（统一 world state → camera-conditioned query → 多视角生成可行）。Student distillation 作为后续阶段加入。优势：降低第一步复杂度，先验证再扩展。劣势：test-time 暂时需要全部相机输入。

**决定**: 选项 B — 先验证 shared decoder 能从统一 world state 生成所有视角。

**后续计划**: 当 Teacher + Shared Decoder 验证 OK 后，回来实现选项 A 的 Student 分支：
- 新增 front-only world state encoder
- 加 distillation loss: `L_world = L2(z_mono, stopgrad(z_full))`
- 冻结 Teacher，只训练 Student encoder
- Test-time 切换为 Student 路径（只需 front_wide + monocular depth）

---

## Decision 003 — World State 表示形式 (2026-04-09)

**问题**: Shared world state `z_t` 用什么数据结构表示？

**选项**:
- A: **BEV latent grid** — ego 坐标系下的鸟瞰图 latent grid，每个网格点存 feature vector。Camera query 通过几何投影采样。优势：空间结构明确，camera query 是精确几何操作，LiDAR 可直接监督 BEV occupancy/height，驾驶场景天然适合 BEV（BEVFormer/UniAD 验证过），view-graph consistency 在 BEV 空间自然成立。劣势：需要实现 BEV encoder（LSS 或 cross-attention lifting），对天空/远处信息不友好，需要定义 BEV 范围和分辨率。
- B: **Compact spatial latent tokens（Perceiver 风格）** — 一组 learnable spatial tokens，通过 cross-attention 从所有相机特征聚合。优势：灵活，不需要几何先验，与现有 transformer 架构天然兼容。劣势：缺少显式空间结构，camera query 设计需要模型自己学哪些 token 对应哪个视角，数据效率低。
- C: **扩展现有 DualMemory token 方案** — 把现有 geometry_tokens (RGBD) + appearance_tokens (RGB) 从 1 个 source 扩展到 6 个相机的 token 拼接。优势：改动最小，复用现有代码。劣势：不是真正的 shared world state，是 multi-view token bag，低 overlap 场景下约等于独立生成每个视角。

**决定**: 选项 A — BEV latent grid。

**核心理由**:
1. 低 overlap 场景下，模型不能靠 2D visual similarity 桥接视角，必须理解 3D 结构。BEV 天然提供这个先验。
2. Camera query 在 BEV 下是精确几何投影，不需要模型自己学"rear_left 应该看哪些 token"。
3. 有 LiDAR GT，可以直接监督 BEV（occupancy/height），这是 B/C 方案无法利用的免费信号。
4. View-graph consistency 在 BEV 空间自然成立（相邻 frustum 在 BEV 有重叠区域）。
5. 驾驶场景 BEV 已被 BEVFormer/BEVDet/UniAD 充分验证。

**备选回退**: 如果 BEV encoder 实现复杂度过高或训练不收敛，回退到选项 B（learnable latent tokens + pose-conditioned attention）。这个方案架构更简单，与现有 perceiver cross-attention 直接兼容，可以快速验证 shared world state 的概念。

---

## Decision 004 — BEV 参数与 Encoder 选型 (2026-04-09)

**关键约束**: 推理时只有 front_wide video + camera pose，无 LiDAR、无其他相机。架构必须兼容未来 front-only Student。

### 4a. BEV 范围

**选项**:
- A: ±50m × ±50m (100m × 100m) — 标准 BEV 感知范围 ✅ **选定**
- B: 前方 80m + 后方 30m × ±40m — 非对称
- C: ±30m × ±30m — 紧凑

**决定**: 选项 A — ±50m × ±50m。Teacher 有 LiDAR 360° 完整覆盖。未来 Student 的 front 120° frustum 覆盖 BEV 前半区域，后半区域由 BEV completion module 补全（distillation 训练）。

### 4b. BEV 分辨率

**选项**:
- A: 0.5m/pixel → 200×200 grid (40K cells) ✅ **选定**
- B: 0.25m/pixel → 400×400 grid (160K cells)

**决定**: 选项 A — 0.5m/pixel，200×200。标准规模，每个 cell 存 128-dim feature vector。经 BEV backbone (轻量 CNN) 处理后压缩给 diffusion cross-attention。

### 4c. BEV Encoder 选型

**选项**:
- A: **LSS (Lift-Splat-Shoot)** — 用 depth 把 2D image feature lift 到 3D pillar → 压缩到 BEV。Teacher 用 LiDAR 精确 depth（纯几何操作），未来 Student 用 monocular depth（同一 pipeline，只是 depth 精度变化）。优势：简单、几何精确、Teacher/Student 共用架构。劣势：BEV 质量直接依赖 depth 质量。
- B: **Cross-attention lifting (BEVFormer 风格)** — BEV query 通过 deformable attention 从各相机 feature 采样。优势：不需要显式 depth，更灵活。劣势：实现复杂（需要 deformable CUDA kernel），单相机推理时 attention 非常稀疏效果差。

**决定**: 选项 A — LSS。

**核心理由**:
1. Teacher 和 Student 可以用**同一个 encoder 架构**，只是输入不同（6 cam + LiDAR depth vs 1 cam + monocular depth）
2. LiDAR depth 让 Teacher 的 lift 操作是精确几何，不需要学 depth distribution
3. 未来 DepthCrafter 改进 → LSS 直接受益（更好的 depth = 更好的 BEV）
4. BEVFormer 的 deformable attention 在单相机场景下覆盖太稀疏，不适合 front-only inference

**备选回退**: 如果 monocular depth 质量不足以支撑 Student 的 LSS lift，可以在 Student 阶段给 LSS 加一个 learnable depth refinement module，或者混合使用 LSS + cross-attention。

---

## Decision 005 — Shared Decoder 生成方式 (2026-04-09)

**问题**: 如何从 BEV world state 生成 5 个 target 视角的视频？

**硬件约束**: H200 GPU，单卡 141GB VRAM。

**选项**:
- A: **逐视角生成** — 每个 target camera 单独跑一次 diffusion forward pass，BEV features 通过 frustum 投影采样为 camera-specific tokens 后送入 perceiver cross-attention。优势：最大程度复用现有 CrossTransformer3DModel，改动小。劣势：5 次 forward pass，无法在 decoder 内部做 cross-view attention。
- B: **多视角同时生成** — 5 个 target views 的 denoising latents 拼在 batch 维度 [5, seq, dim]，BEV features 作为共享 KEY/VALUE，一次 forward pass 同时生成。优势：计算效率高，可以在内部加 cross-view attention 增强多视角一致性。劣势：需要修改 transformer 架构，显存压力更大。

**决定**: 选项 B — 多视角同时生成。

**内存预算（单卡 H200, 141GB, gradient checkpointing ON）**:

| 组件 | 内存 |
|---|---|
| Model weights (bf16, shared) | 4 GB |
| Optimizer (trainable ~236M params, AdamW fp32) | 3 GB |
| 5× view activations (grad ckpt) | 10 GB |
| BEV encoder + features | 5 GB |
| VAE encode/decode (6 input + 5 output) | 5 GB |
| Text encoder inference | 1 GB |
| CUDA context + buffers | 3 GB |
| **Total** | **~31 GB** |
| **剩余** | **~110 GB** |

结论：H200 有充足余量，可以支撑更大 batch 或更高分辨率。

**Cross-View Attention 设计**:
- 不做全序列互 attend（5 × 17,550 tokens → 87,750² 太贵）
- 每 6 个 transformer block 插一个轻量 Cross-View Exchange Layer（共 5 个插入点）
- 每个视角通过 learned pooling 产出 64 个 summary tokens
- 5 views × 64 tokens = 320 tokens 组成 view exchange sequence
- 每个视角的 full tokens attend to 这 320 个 summary tokens
- 内存开销：O(17550 × 320 × 5) ≈ 可忽略

**备选回退**: 如果 cross-view attention 训练不稳定，先关闭它，仅靠 BEV 共享性 + view-graph loss 保证一致性（退化为选项 A 的批量版本）。

---

## Decision 006 — View-Graph Consistency Loss (2026-04-09)

**问题**: 如何保证相邻视角之间的一致性？

**Rig Graph 定义**:
```
front <-> front_left <-> rear_left <-> rear
front <-> front_right <-> rear_right <-> rear
```

**选项**:

- A: **BEV 重叠区域一致性** — 相邻相机的 frustum 在 BEV 空间有重叠区域，从 BEV 分别投影到两个相邻相机后，重叠区域的 decoded pixels 应该一致。优势：直接利用 BEV 几何结构，loss 定义清晰且有物理意义。劣势：部分相邻相机 overlap 很小。 ✅ **选定**
- B: **Decoder feature 一致性** — 相邻视角在 cross-view exchange layer 的 summary tokens 做 cosine/L2 loss。优势：latent space 约束，不依赖像素级 overlap。劣势：比较抽象，不一定直接改善视觉一致性。
- C: **先不加，靠 BEV + cross-view attention 隐式保证** — 第一版不加显式 loss，减少调参维度。优势：简化实现。劣势：一致性可能不够。

**决定**: 选项 A — BEV 重叠区域一致性。

**实现方式**:
1. 对 rig graph 中每条边 (i, j)，计算两个相机 frustum 在 BEV 上的重叠区域
2. 从 BEV 分别投影到相机 i 和相机 j 的图像空间
3. 在重叠区域对 decoded RGB 做一致性 loss（L1 或 perceptual）
4. `L_graph = sum_{(i,j) in E} Consistency(decoded_i, decoded_j, overlap_mask_{ij})`

**Graph 边（5 条）**:
- front <-> front_left
- front <-> front_right
- front_left <-> rear_left
- front_right <-> rear_right
- rear_left <-> rear (rear_tele)
- rear_right <-> rear (rear_tele)

（共 6 条边）

**注意**: rear_left (70°) 和 rear_tele (30°) 的 overlap 可能很小。如果某条边的 overlap 面积低于阈值，该边的 loss 权重自动衰减或跳过。

**备选回退**: 如果像素级一致性 loss 导致训练不稳定（artifact、模糊），改用选项 B（feature 级一致性），或者降低 L_graph 权重让它只起 soft regularization 作用。

---

## Decision 007 — 训练阶段策略 (2026-04-09)

**问题**: 是否先从单帧 BEV 开始验证，再扩展到 video clip？

**选项**:

- A: **分阶段** — Stage 1 单帧验证 BEV → Stage 2 扩展到 video clip → Stage 3 加 view-graph loss。优势：逐步验证，每步排错。劣势：慢，单帧阶段不能利用 temporal information。
- B: **直接 video clip** — 从一开始就用 8-frame clip 训练，所有 loss（RGB recon + depth + BEV overlap consistency）同时开启。优势：一步到位，CogVideoX 本身就是 video model 不需要单帧适配。劣势：如果出 bug 更难排查。 ✅ **选定**

**决定**: 选项 B — 直接从 video clip 开始。

**理由**: CogVideoX backbone 本身是 video diffusion model，其 temporal attention 和 positional encoding 都是为 video 设计的。单帧训练反而是一种退化使用，可能需要额外适配。直接用 video clip 更自然。

**训练 schedule**:
1. 初期: L_rgb + L_depth 权重高，L_graph 低 — 先学会从 BEV 生成各视角
2. 中期: 逐步增大 L_graph — 加强相邻视角一致性
3. 后期: 所有 loss 稳定，fine-tune 到收敛

**备选回退**: 如果 video clip 训练从一开始就不收敛，回退到单帧预训练 BEV encoder + decoder，验证核心路径后再扩展到 video。
