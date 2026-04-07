# 6-Camera Rig Finetuning Notes for a TrajectoryCrafter-Style Model

This note summarizes the current training design decisions for adapting a `TrajectoryCrafter`-style model to our autonomous-driving multi-camera rig data.

Current data root:

- `/scratch/project/prj-02-phai-lab/lulin/longtail/data_10chunk/by_uuid`

Current scope:

- first training version only uses `front` as source
- first target set is restricted to `cross_left` and `cross_right`
- later we will expand to more cameras

## 1. Core Idea

Instead of reproducing the original TrajectoryCrafter setup exactly, we adapt it to a more natural autonomous-driving setting:

- real multi-camera synchronized supervision
- geometry-guided target-view rendering
- conditional video generation

This means:

- source views come from real rig cameras
- target views come from other real rig cameras
- rig calibration gives us direct geometric supervision
- lidar can provide depth, so we do not need to rely on DepthCrafter as the geometry prior

## 2. Difference From Original TrajectoryCrafter

Original TrajectoryCrafter:

- input: monocular video
- target: user-defined virtual camera trajectory
- depth prior: estimated from the source video
- supervision: not naturally given by a real synchronized target camera

Our 6-camera rig version:

- input: real front camera video
- target: real synchronized target camera video
- depth prior: lidar-projected front-view depth
- supervision: direct synchronized target-camera RGB video

So the new task is closer to:

- `front video + geometry prior + target camera condition -> target camera video`

instead of:

- `monocular video + virtual trajectory -> novel-view video`

## 3. Current First-Version Scope

We will start with the simplest stable version:

- source camera is always `front`
- target camera is randomly chosen from:
  - `camera_cross_left_120fov`
  - `camera_cross_right_120fov`

Why start here:

- these two cameras are closest to the front camera
- baseline geometry is easier
- appearance gap is smaller than rear or tele cameras
- the learning problem is cleaner

Later expansion:

- open target cameras to all non-front cameras
- optionally open source views to:
  - `front`
  - `front + cross_left + cross_right`
- optionally move toward continuous virtual viewpoints between rig cameras

## 4. Training Sample Definition

Each training sample should correspond to one synchronized clip from one `uuid`.

Recommended sample structure:

```python
sample = {
    "uuid": str,
    "target_camera": str,

    "source_frames": torch.Tensor,      # [T, 3, H, W]
    "target_frames": torch.Tensor,      # [T, 3, H, W]

    "source_depth": torch.Tensor,       # [T, 1, H, W]
    "warp_render": torch.Tensor,        # [T, 3, H, W]
    "warp_mask": torch.Tensor,          # [T, 1, H, W]

    "source_K": torch.Tensor,           # [3, 3] or [T, 3, 3]
    "target_K": torch.Tensor,           # [3, 3] or [T, 3, 3]
    "T_target_from_source": torch.Tensor,  # [4, 4] or [T, 4, 4]

    "target_camera_id": int,            # discrete camera identity
    "target_pose_token": torch.Tensor,  # optional continuous pose encoding
}
```

## 5. Where Each Field Comes From

For one `uuid`, we expect:

- raw multi-camera videos
- timestamp parquet files
- calibration parquet files
- lidar parquet files

The current directory structure already supports this well.

Relevant subtrees include:

- `camera/.../*.mp4`
- `camera/.../*.timestamps.parquet`
- `calibration/camera_intrinsics/...`
- `calibration/sensor_extrinsics/...`
- `lidar/lidar_top_360fov/...`

### 5.1 source_frames

Use:

- `camera_front_wide_120fov` or its undistorted equivalent

This is always the source clip in the first version.

### 5.2 target_frames

Randomly choose one of:

- `camera_cross_left_120fov`
- `camera_cross_right_120fov`

Use the real synchronized target video frames as the ground-truth supervision.

### 5.3 source_depth

Do not use DepthCrafter in the first version.

Instead:

- project lidar into the front camera
- produce front-view depth

This can be sparse at first.
We can densify later if needed.

Good enough first pass:

- z-buffer style projection
- nearest splat / raster fill
- simple hole filling if needed

### 5.4 warp_render

Use:

- front RGB
- front depth from lidar
- front camera intrinsics
- target camera intrinsics
- front-to-target extrinsics

Then render a rough target-view image sequence by geometric reprojection.

This is the geometric prior.
It plays the same role as `cond_video` in the original TrajectoryCrafter pipeline.

### 5.5 warp_mask

This is the validity / visibility mask associated with the geometric render.

It indicates:

- valid reprojected pixels
- holes / disocclusions / missing regions

This plays the same role as `cond_masks` in the original pipeline.

### 5.6 target_camera_id

In the first version, this should be a simple discrete embedding:

- `cross_left`
- `cross_right`

This is the easiest way to condition the model on the target view.

### 5.7 target_pose_token

Optional in the first version.

Could later encode:

- relative rotation
- relative translation
- camera intrinsics difference

For the first version, discrete camera id is enough because the rig is fixed.

## 6. Minimal Training Objective

The first version should be framed as:

- input: `source_frames + warp_render + warp_mask + target_camera_id`
- target: `target_frames`

This is the cleanest supervision setup.

In a diffusion implementation, the natural latent target is:

- target video latents

And the model predicts:

- diffusion noise on target latents

So the first training loss should be:

- standard diffusion noise-prediction loss

Avoid adding too many extra losses in the first runnable version.

## 7. First-Version Temporal Settings

Recommended first clip length:

- `T = 16` or `T = 24`

Why:

- easier synchronization
- easier debugging
- lower memory use
- quicker experiments

Do not jump directly to very long clips until the data pipeline is stable.

## 8. First-Version Spatial Settings

Recommended:

- geometry / reprojection stage can use a higher resolution
- generation stage should use a stable training resolution such as:
  - `384 x 672`

This stays close to the current TrajectoryCrafter inference setting while keeping training practical.

## 9. Why Restrict To cross_left / cross_right First

This is an intentional curriculum decision.

Benefits:

- smaller viewpoint gap from front
- fewer severe disocclusions
- easier geometric reprojection
- easier to verify if the model is learning anything meaningful

Risks avoided in the first version:

- large blind spots
- rear-view appearance shift
- tele / focal-length mismatch complexity
- failure modes dominated by geometry rather than generation

## 10. Important Things To Watch Out For

### 10.1 Timestamp alignment

This is critical.

Even small synchronization errors will make the target supervision look wrong.
Before training anything, verify:

- front and target camera frames are aligned tightly enough
- lidar is aligned to the selected front frame timestamps

### 10.2 Undistortion consistency

Do not mix inconsistent camera versions.

Pick one consistent convention for the first version:

- ideally use undistorted source and undistorted target
- ensure intrinsics match the undistorted images

### 10.3 Sparse lidar depth

Front-view lidar projection may be sparse, especially far away.

That is okay for version 1, but keep in mind:

- sparse depth can produce poor warp priors
- poor warp priors can shift too much burden onto the generator

So this should be measured early.

### 10.4 Dynamic objects

Cars, pedestrians, and cyclists will break naive static-scene reprojection assumptions.

This is expected.

The model must learn to repair these errors, but if the warp is too bad, training quality will suffer.
This is one reason why starting with nearby side cameras is a good idea.

### 10.5 Camera identity leakage

If the target is always a fixed pair of cameras, the model may overfit to:

- left-specific artifacts
- right-specific artifacts
- rig biases rather than general viewpoint transformation

That is acceptable for the first stage, but later expansion is important.

### 10.6 Focal length / FOV mismatch

Even among front-adjacent cameras, FOV differences matter.

Later, if we expand to tele or rear cameras, this becomes a much bigger modeling issue.

## 11. Recommended Progression

Stage 1:

- source fixed as front
- target in `{cross_left, cross_right}`
- lidar depth prior
- warp render + mask
- discrete target camera id

Stage 2:

- keep source fixed as front
- open target to all non-front cameras

Stage 3:

- allow multi-source input:
  - `front`
  - `front + cross_left + cross_right`

Stage 4:

- consider continuous pose conditioning beyond discrete camera ids
- move toward virtual viewpoints between real cameras

## 12. Relation To CogVideoX-Fun

TrajectoryCrafter itself does not publicly release a full training pipeline.

So the likely implementation path is:

- keep the TrajectoryCrafter-style conditioning design
- refer to `CogVideoX-Fun` for trainer / data / diffusion training structure
- build a custom dataset and condition preparation layer for our rig

This means the core engineering split is:

- data and geometry construction from our rig
- diffusion training scaffold adapted from CogVideoX-Fun
- conditional input design inspired by TrajectoryCrafter

## 13. First-Version Bottom Line

The first practical training sample should be:

- source: front clip
- target: randomly chosen `cross_left` or `cross_right` clip
- geometry prior: lidar-derived front depth, then warp to target
- conditioning: warp render, warp mask, target camera id
- supervision: real synchronized target RGB clip

This is the cleanest and most defensible version to build first.

