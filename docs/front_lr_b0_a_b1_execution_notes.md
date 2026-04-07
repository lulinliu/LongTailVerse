# Front-Left-Right B0/A/B1 Execution Notes

## Scope

This note narrows the roadmap to the most practical first target:

- source view: `front`
- target views:
  - `cross_left`
  - `cross_right`

Everything else:

- `front_tele`
- `rear_left`
- `rear_right`

should be treated as future expansion, not part of the immediate mainline plan.

## Why Restrict To Left/Right First

This is the cleanest first deployment-relevant problem because:

- `cross_left/right` are the closest views to `front`
- geometry transfer is easier
- appearance shift is smaller
- occlusion patterns are milder than rear views
- we can validate the full monocular-training strategy before opening harder targets

So the immediate goal is:

- `front monocular video -> cross_left / cross_right videos`

not the full 5-view problem yet.

## Final Inference Assumption For This Phase

The intended inference pipeline for this narrowed phase is:

1. input a `front` monocular video
2. estimate `front` depth using `DepthCrafter`
3. warp from `front` to `cross_left` or `cross_right`
4. run the generator
5. output the novel-view video

Important:

- there is no lidar at inference time
- so the training stages must progressively move toward monocular priors

## Stage B0

## Objective

Train the generator first, before finetuning `DepthCrafter`.

This stage is for:

- testing whether the generator can already learn the `front -> left/right` mapping
- measuring how much it depends on clean vs noisy geometry priors
- building a deployment-relevant baseline before changing the depth model

## Training Inputs

For each sample:

- source clip: `front`
- target clip: one of:
  - `cross_left`
  - `cross_right`
- geometry prior: randomly choose one:
  - `GT lidar` projected to `front` and then warped to target
  - off-the-shelf `DepthCrafter` depth on `front`, then warped to target

## B0 Implementation Notes

The implemented B0 path now uses an explicit two-resolution setup:

- `geometry_size = 576 x 1024`
- `output_size = 384 x 672`

Reason:

- `DepthCrafter` runs stably at the original TrajectoryCrafter-style geometry resolution
- the video generator still trains at the lower diffusion resolution
- warp priors are built at `geometry_size` and then resized to `output_size`

The implemented training path does not run `DepthCrafter` or lidar projection online inside the dataloader.
Instead it uses two precomputed full-sequence front-depth caches:

1. read the aligned `front` clip at `geometry_size`
2. build and store:
   - off-the-shelf `DepthCrafter` front-depth sequence
   - `GT lidar -> front` depth sequence
3. during training, choose an arbitrary valid `start_index`
4. slice the aligned depth sequence for that clip
5. warp from `front` to target at `geometry_size`
6. resize:
   - `source_depth`
   - `warp_render`
   - `warp_mask`
   to `output_size`

This keeps frame/depth alignment explicit and avoids hidden fallback behavior.

## Recommended Prior Ratio

Start with:

- `70% GT lidar`
- `30% off-the-shelf DepthCrafter`

Rationale:

- `GT lidar` makes early training stable
- `DepthCrafter` begins exposing the generator to inference-time noise

## Model Parameters To Train

Start conservative:

- keep the current conditioning-only stage-1 setup

That means:

- train `ref_patch_embed`
- train `perceiver_cross_attention`
- keep the rest of the generator frozen

Do not start with full-model finetuning yet unless this baseline clearly saturates.

## Dataset Contract For B0

Each sample should contain:

- `source_frames`
- `target_frames`
- `target_camera_id`
- `prior_source`
- one active `source_depth`
- one active `warp_render`
- one active `warp_mask`

Where `prior_source` is one of:

- `lidar`
- `depthcrafter`

and the sample assembly can construct either branch with no silent fallback.

## Success Criteria For B0

B0 is successful if:

- left/right generation is visually plausible
- the model clearly uses geometry priors
- `DepthCrafter`-based training samples do not collapse
- we can measure the gap between lidar-prior and monocular-prior quality

Current smoke validation result:

- full-seq `DepthCrafter` cache job `68801` passed
- full-seq lidar cache job `68802` passed
- 1-step mixed-prior training job `68803` passed
- cache artifacts:
  - `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_b0_fullseq_smoke/depthcrafter_cache/fullseq_h_576_w_1024/0012c147-11d8-4ec5-ac16-f3bbcb9ffb28/front_depth.pt`
  - `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_b0_fullseq_smoke/lidar_cache/fullseq_h_576_w_1024/0012c147-11d8-4ec5-ac16-f3bbcb9ffb28/front_depth.pt`
- training artifacts:
  - `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_b0_fullseq_smoke/train/checkpoints/stage1_step_000001.pt`
  - `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_b0_fullseq_smoke/train/previews/stage1_preview_step_000001.mp4`
  - `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/stage1_runs_b0_fullseq_smoke/train/train_log.jsonl`
- recorded smoke loss:
  - `0.16609516739845276`

## Stage A

## Objective

Finetune `DepthCrafter` specifically for the `front` camera domain using lidar supervision.

This stage exists to improve the actual inference-time geometry prior.

## Training Inputs

- input: `front` monocular clip
- target: front-view lidar-projected depth

## Supervision

Because lidar depth is sparse:

- compute depth loss only on valid lidar pixels
- keep the supervision masked

Recommended losses:

- masked `L1` depth loss
- optionally masked `SILog` or scale/shift-invariant depth loss
- optional temporal smoothness regularization

## Output Of Stage A

The output is:

- a finetuned `DepthCrafter`

This model should then replace the off-the-shelf one used in B0.

## What We Want To Learn From A

After A, we want to know:

- how much front-view depth quality improves
- whether warp priors for `cross_left/right` become cleaner
- whether the biggest remaining failure mode is still geometry quality or already generator quality

## Stage B1

## Objective

Return to the generator and retrain or continue training with the improved monocular prior.

This is the stage that should bring training closer to final monocular inference.

## Training Inputs

For each sample:

- source clip: `front`
- target clip:
  - `cross_left`
  - `cross_right`
- geometry prior: randomly choose one:
  - `GT lidar`
  - finetuned `DepthCrafter`

## Recommended Prior Ratio

At B1, flip the bias:

- `20% GT lidar`
- `80% finetuned DepthCrafter`

Rationale:

- final deployment is monocular-only
- the generator should now mostly see the improved monocular prior
- a small amount of `GT lidar` still helps keep geometry anchored

## What To Train In B1

Default recommendation:

- continue from the B0 generator checkpoint
- keep the same conditioning-heavy trainable modules first

If B0 already showed that conditioning-only capacity is not enough, then B1 is the moment to consider opening more of the `CogVideoX` transformer.

## Optional B1 Late Phase

If needed, add a short late phase:

- `100% finetuned DepthCrafter`
- still only for `cross_left/right`

This gives the closest train/infer match for the first deployment target.

## Suggested Experimental Order

For this narrowed plan, the cleanest sequence is:

1. `B0-lidar-only`
- only GT lidar priors

2. `B0-depth-only`
- only off-the-shelf `DepthCrafter` priors

3. `B0-mixed`
- mixed `GT lidar / DepthCrafter`

4. `A`
- finetune `DepthCrafter`

5. `B1-mixed`
- mixed `GT lidar / finetuned DepthCrafter`

6. optional `B1-mono-only`
- only finetuned `DepthCrafter`

This sequence gives the cleanest answer to:

- how much generator robustness matters
- how much depth adaptation matters
- whether monocular-only deployment is realistic for left/right first

## What Should Stay In Future Plan

The following should be deliberately postponed:

- `front_tele`
- `rear_left`
- `rear_right`
- full 5-view deployment
- continuous virtual viewpoints
- multi-source conditioning
- end-to-end joint training of depth + generator

These are future extensions, not first-phase execution targets.

## Immediate Practical Recommendation

If we are choosing what to implement next, the most practical next move is:

1. adapt the current generator trainer to support mixed priors for `front -> cross_left/right`
2. run B0 with the current conditioning-only training setup
3. only after that, start the `DepthCrafter` finetune stage

So the immediate working plan is:

- first implement `B0` for left/right only
- then implement `A`
- then return for `B1`
