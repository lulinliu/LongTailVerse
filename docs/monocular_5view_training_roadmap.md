# Monocular 5-View Training Roadmap

## Goal

The final deployment target is:

- input: one `front` monocular video
- output: the other 5 camera-view videos

This means the final inference pipeline does **not** have lidar.
So even though lidar is available during training, the training roadmap should gradually move toward a monocular-only geometry prior.

In practice, this means:

- use `GT lidar` early as a strong teacher prior
- use `DepthCrafter` as the inference-time prior
- progressively shift the generator toward the monocular prior distribution

## Core Principle

Because final inference has no lidar, the model should **not** be trained forever under a lidar-dominant geometry regime.

Instead, the roadmap should do three things:

1. teach the generator how to use geometry
2. improve the monocular depth model with lidar supervision
3. align the final generator training distribution with monocular inference

This is why the recommended order is:

- `B0`: generator training first, with mixed geometry priors
- `A`: finetune `DepthCrafter`
- `B1`: generator training again, now using the improved monocular prior

Optionally:

- `B2`: a short final alignment phase dominated by monocular priors

## Final Inference Target

The desired inference stack is:

1. input `front` monocular video
2. run `DepthCrafter` on the front video
3. build target-view warp priors for the other 5 views
4. run the view-generation model for each target view
5. output:
   - `cross_left`
   - `cross_right`
   - `front_tele`
   - `rear_left`
   - `rear_right`

So the final training plan should prepare the system for that exact setup.

## Stage B0: Generator First With Mixed Priors

### Objective

Train the generator side first, before touching `DepthCrafter`.

The purpose is:

- verify that the model can learn cross-view generation at all
- quantify the robustness gap between perfect and noisy geometry priors
- avoid spending time on depth finetuning before proving the generator side is the right target

### Inputs

For each training sample:

- source video: `front`
- target video: start with `cross_left` and `cross_right`
- geometry prior: randomly choose one of:
  - `GT lidar` projected depth -> warp prior
  - off-the-shelf `DepthCrafter` depth -> warp prior

### Recommended Starting Scope

First start small:

- source: `front`
- targets:
  - `cross_left`
  - `cross_right`

After the first stable result, expand target views to the remaining 5-view setting.

### Prior Mixing

Suggested initial mixture:

- `70% GT lidar`
- `30% off-the-shelf DepthCrafter`

Rationale:

- `GT lidar` stabilizes the geometry-conditioned generation problem
- `DepthCrafter` introduces inference-like noise early

### What To Train

Start conservative:

- current stage-1 conditioning-heavy modules only

That means:

- `ref_patch_embed`
- `perceiver_cross_attention`

If this saturates, then open more of the `CogVideoX` transformer.

### What This Stage Should Tell Us

After `B0`, we want to know:

- can the generator already exploit geometry priors well?
- how big is the quality gap between:
  - `GT lidar` prior
  - current monocular prior
- is the generator capacity the main bottleneck, or is depth quality the bottleneck?

## Stage A: Finetune DepthCrafter

### Objective

Adapt `DepthCrafter` to the front-view autonomous-driving domain using lidar supervision.

The purpose is:

- improve the monocular geometry prior
- reduce the train/infer mismatch that comes from relying on a generic monocular depth model

### Inputs

- input: `front` monocular video
- target: projected lidar depth on the front camera

### Supervision

Because lidar depth is sparse after projection:

- depth losses should be masked
- only valid lidar pixels should contribute to supervision

Possible losses:

- masked `L1`
- masked `BerHu`
- masked scale/shift-invariant depth loss
- optional temporal consistency regularization

### Why This Comes After B0

Doing `A` after `B0` is useful because:

- we already know whether the generator is sensitive to noisy depth priors
- we avoid over-investing in depth before identifying the real bottleneck
- we get a cleaner research story and ablation sequence

## Stage B1: Generator Retraining With Improved Monocular Priors

### Objective

Return to the generator side after `DepthCrafter` has been finetuned.

Now we want the generator to learn from:

- `GT lidar` as a teacher prior
- finetuned `DepthCrafter` as the realistic inference prior

### Recommended Prior Mixture

At this stage, reverse the earlier bias.

Suggested mixture:

- `20% GT lidar`
- `80% finetuned DepthCrafter`

Rationale:

- the final deployed system is monocular-only
- the generator should mostly learn to work with the improved monocular prior
- a small amount of `GT lidar` still helps prevent geometry collapse

### Target Views

This is where I recommend expanding to the real deployment target:

- source: `front`
- targets:
  - `cross_left`
  - `cross_right`
  - `front_tele`
  - `rear_left`
  - `rear_right`

This stage should be the first one that seriously trains for the final 5-view objective.

## Optional Stage B2: Final Monocular Alignment

### Objective

Run a short final phase where the geometry prior comes almost entirely, or entirely, from the finetuned `DepthCrafter`.

Suggested setup:

- `100% finetuned DepthCrafter` prior
- short schedule
- same 5-target-view setup

This stage exists only to minimize the final train/test mismatch.

### Why It Can Help

Even if `B1` already uses an `80/20` mixture, a short pure-monocular phase may improve final deployment stability, especially for the more difficult rear views.

## Practical Stage Schedule

The full recommended roadmap is:

1. `B0-small`
- source: `front`
- targets: `cross_left`, `cross_right`
- priors: `70% GT lidar / 30% off-the-shelf DepthCrafter`
- train: conditioning-heavy generator modules

2. `B0-full`
- source: `front`
- targets: all 5 target views
- priors: `70% GT lidar / 30% off-the-shelf DepthCrafter`
- train: same generator setup or broadened transformer finetune if needed

3. `A`
- finetune `DepthCrafter` on front-view videos with lidar supervision

4. `B1`
- source: `front`
- targets: all 5 target views
- priors: `20% GT lidar / 80% finetuned DepthCrafter`
- train: generator again

5. `B2` optional
- source: `front`
- targets: all 5 target views
- priors: `100% finetuned DepthCrafter`
- short final alignment phase

## Why This Roadmap Matches The Real Deployment

This plan matches the real deployment because:

- early training uses lidar only as a teacher/stabilizer
- the monocular depth model gets explicitly adapted to the domain
- the final generator stages are dominated by monocular priors

So the training path becomes:

- teach geometry with clean priors
- improve the monocular prior
- make the generator depend on the monocular prior

This is much more consistent with the intended inference pipeline than a lidar-only training design.

## Generator Capacity Strategy

For the generator side, I recommend:

### First pass

- keep the current conditioning-only stage-1 setup

### If insufficient

- open more of the `CogVideoX` transformer
- still keep `text encoder` and `VAE` frozen first

### Only later if needed

- consider near-full or full transformer finetuning

I would not start with the most aggressive full-model training before the mixed-prior strategy itself is validated.

## Main Research Questions This Roadmap Answers

This roadmap gives clean answers to:

1. can the generator learn the cross-view task under mixed priors?
2. how much does monocular depth quality limit final generation quality?
3. does finetuning `DepthCrafter` significantly reduce the monocular gap?
4. how much lidar prior is still useful late in training?
5. how hard are the extra target views beyond `cross_left/right`?

## My Current Recommendation

If the final deployment is truly:

- `front monocular video -> remaining 5 views`

then the best overall roadmap is:

- `B0 -> A -> B1 -> optional B2`

with the final stages increasingly dominated by the finetuned monocular depth prior.

That gives the cleanest balance between:

- training stability
- geometry quality
- deployment realism
- research clarity
