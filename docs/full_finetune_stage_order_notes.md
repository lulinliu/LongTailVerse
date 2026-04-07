# Full Finetune Stage Order Notes

## Question

Should we train the generator side first (`Stage B`) and only finetune `DepthCrafter` later (`Stage A`)?

Short answer:

- yes, this is a very reasonable order
- I currently recommend `B0 -> A -> B1`, not only `A -> B`

Where:

- `B0`: train the generation model first with mixed geometry priors
- `A`: finetune `DepthCrafter` with lidar supervision
- `B1`: refresh or continue generator training with the improved depth prior

## Why `B` Before `A` Can Be Better

The key reason is that the final system quality depends on two things:

1. how good the geometry prior is
2. how robust the generator is to imperfect geometry

If we start from `A` only:

- we spend a lot of time improving monocular depth first
- but we still do not know how much of the final failure comes from:
  - geometry quality
  - generator capacity / conditioning design
  - training mismatch between ideal and noisy priors

If we start from `B0` first:

- we quickly learn whether the current generation stack can already use:
  - ideal geometry from GT lidar
  - noisy geometry from off-the-shelf `DepthCrafter`
- we directly measure how sensitive the generator is to geometry noise
- we get a cleaner ablation before changing the depth model itself

So `B0` gives us a baseline for:

- "what happens if we keep the current `DepthCrafter` unchanged?"
- "how much gap is left between GT-lidar prior and monocular-depth prior?"

That makes `A` much more informed.

## Recommended Order

### Stage B0: Generator First

Train the generator side first, before finetuning `DepthCrafter`.

Use mixed priors:

- `GT lidar` warp prior
- current off-the-shelf `DepthCrafter` warp prior

The simplest version is per-sample random mixing:

- with probability `p`, use GT lidar prior
- with probability `1-p`, use `DepthCrafter` prior

Initial recommendation:

- start from `p = 0.5`
- keep the current stage-1 conditioning-only setup first
- then optionally open up more of the `CogVideoX` transformer if needed

Goals of `B0`:

- verify the generator can learn cross-view generation under mixed priors
- quantify the gap between ideal and realistic priors
- build a strong deployment-relevant baseline before touching `DepthCrafter`

### Stage A: DepthCrafter Finetune

After `B0`, finetune `DepthCrafter` on your front camera videos with lidar supervision.

Inputs:

- front monocular video

Targets:

- front-view lidar-projected depth

Important note:

- lidar depth is sparse after projection, so supervision should be masked
- losses should be computed only on valid lidar pixels

Reason to do `A` after `B0`:

- by then we already know how much the generator suffers from current depth quality
- this tells us whether `DepthCrafter` finetuning is likely to buy a lot
- we avoid over-investing in depth before proving the generator side is the bottleneck

### Stage B1: Generator Refresh

Once `DepthCrafter` is improved, come back to the generator.

Use mixed priors again, but now replace the off-the-shelf monocular prior with the finetuned one:

- `GT lidar` prior
- finetuned `DepthCrafter` prior

This stage is important because:

- the generator will have been partially adapted to the earlier prior distribution
- once the monocular prior improves, the generator should be exposed to that new distribution too

This can be:

- continued training from `B0`
- or a fresh run if needed for a cleaner comparison

## Why Not Do `A` First

Doing `A -> B` is still valid, but it has some downsides:

- it delays feedback on whether the generator architecture is already the real bottleneck
- it mixes two unknowns:
  - "do we need better depth?"
  - "does the generator even use the prior well?"
- it risks spending time on depth adaptation before we know whether the cross-view diffusion side is the limiting factor

So my current opinion is:

- `A -> B` is defensible
- `B0 -> A -> B1` is more informative and usually better for research iteration

## What `B0` Should Train

There are two versions.

### Conservative `B0`

- keep the current stage-1 conditioning-only setup
- train:
  - `ref_patch_embed`
  - `perceiver_cross_attention`
- priors:
  - mix `GT lidar` and current `DepthCrafter`

Pros:

- low risk
- fast to test

Cons:

- may underfit if the main limitation is the frozen backbone

### Aggressive `B0`

- open up much more of the `CogVideoX` transformer
- still keep `text encoder` and `VAE` frozen
- use mixed priors

Pros:

- stronger capacity
- closer to true full finetune

Cons:

- more expensive
- harder to debug

My recommendation:

- start with conservative `B0`
- if it saturates early, move to aggressive `B0`

## What `A` Should Train

Finetune `DepthCrafter` only.

Recommended setup:

- input:
  - front rectified video
- target:
  - lidar-projected front depth
- loss:
  - masked depth regression on valid lidar pixels
- optional:
  - scale/shift-invariant depth loss
  - temporal consistency regularization

## Prior Mixing Strategy

The simplest strategy is random mixing.

For each sample, choose one geometry source:

1. `GT lidar`
2. monocular `DepthCrafter`

Better later options:

- schedule the ratio over training
- add a third mode:
  - `GT lidar + synthetic noise`

Suggested curriculum:

- early training:
  - more `GT lidar`
- later training:
  - more monocular prior

This helps the generator first learn geometry usage, then learn robustness.

## Inference Implications

If final deployment is monocular-only:

- the generator must eventually see monocular-style priors during training
- otherwise train/test mismatch remains

That is exactly why the mixed-prior design matters.

The point of `GT lidar` is not to become the only training signal forever.
Its role is:

- provide a clean teacher prior
- stabilize early training
- anchor the geometry-conditioned generation problem

The point of `DepthCrafter` is:

- match the actual inference-time geometry source

So the final system should not rely on only one of them during training.

## Experimental Matrix

The cleanest comparison set is:

1. `B0-lidar-only`
- generator training with only GT lidar priors

2. `B0-depth-only`
- generator training with only current `DepthCrafter` priors

3. `B0-mixed`
- generator training with mixed GT lidar and current `DepthCrafter`

4. `A`
- finetuned `DepthCrafter`

5. `B1-mixed`
- generator training with mixed GT lidar and finetuned `DepthCrafter`

This matrix tells us:

- whether the generator can already exploit geometry
- whether `DepthCrafter` quality is the bottleneck
- whether mixed priors help robustness

## My Current Recommendation

If we want the most informative research order, I recommend:

1. `B0-mixed`
2. `A`
3. `B1-mixed`

This is better than `A -> B` if the goal is:

- faster diagnosis
- cleaner ablations
- a more deployment-relevant monocular system

## Practical Next Step

The next concrete design question is:

- in `B0`, do we keep the current conditioning-only training setup first
- or do we move directly to broader / near-full `CogVideoX` transformer finetuning?

My default recommendation is:

- do `B0` first with the current conditioning-only setup
- use mixed GT-lidar / `DepthCrafter` priors
- only then decide whether we need broader transformer finetuning
