# Front-Wide to Front-Left/Right Dual-Memory Implementation Report

## Purpose

This document is the running implementation and debugging report for the new dual-memory training path described in:

- `docs/superpowers/specs/2026-04-07-frontwide-frountlr-dual-memory-design.md`

It should be updated continuously during:

- data-view preparation
- model integration
- shape debugging
- local smoke tests
- cluster smoke runs
- 8-GPU formal training submission

## Task Summary

- source camera: `front_wide`
- target cameras: `front_left`, `front_right`
- memory design: geometry memory + appearance memory
- target backbone: existing `TrajectoryCrafter / CogVideoX-Fun`
- geometry input: `DepthCrafter`
- LiDAR role: supervision only

## Dataset Summary

- current bundle root:
  `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/posttrain_symlink_bundle_b0/fullseq_h_576_w_1024`
- current intersected sample count:
  `135`
- source sequence length range:
  `600-605`

## Implementation Log

### 2026-04-07

- Wrote initial design spec.
- Created this implementation report template.
- Wrote the implementation plan.
- Added the first task-specific symlink-view builder for `front_wide -> front_left/right`.
- Added a focused unit test covering:
  - UUID filtering by missing `DepthCrafter` cache
  - symlink creation for `by_uuid`, `DepthCrafter`, and `lidar`
  - `source_camera.json`
  - `target_cameras.json`
  - train/val split files
- Verified the new builder test passes locally:
  - `pytest tests/training/test_frontwide_view_builder.py -v`
  - result: `1 passed`

## Debug Log

### Open Issues

- None yet.

### Resolved Issues

- None yet.

## Shape Verification Log

- Pending.

## Smoke Run Log

### Local / Single-Node

- Pending.

### 2-Node 2-GPU

- Pending.

### 8-GPU Formal

- Pending.

## OOM / Resource Notes

- Pending.

## Final Outcomes

- Pending.
