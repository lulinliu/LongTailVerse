# VideoX-Fun vs Current TrajectoryCrafter Finetune

Date: 2026-04-06

## What I checked

- Cloned `VideoX-Fun` to:
  `/scratch/project/prj-02-phai-lab/lulin/longtail/VideoX-Fun`
- Repo source:
  `https://github.com/aigc-apps/VideoX-Fun.git`
- Checked commit:
  `4a86483cc2fca7bd146108382a139e1ddc4ecdbc`

Compared against the current finetune / posttrain path in:

- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/training/train_stage1.py`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/training/dataset_rig_stage1.py`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/training/forward_stage1.py`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/TrajectoryCrafter/training/freeze.py`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/jobs/submit_trajcrafter_b0_mixed_train_long_16nodes_4gpu.sbatch`

Relevant `VideoX-Fun` files:

- `/scratch/project/prj-02-phai-lab/lulin/longtail/VideoX-Fun/README.md`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/VideoX-Fun/scripts/cogvideox_fun/train.sh`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/VideoX-Fun/scripts/cogvideox_fun/train.py`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/VideoX-Fun/scripts/cogvideox_fun/README_TRAIN.md`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/VideoX-Fun/scripts/cogvideox_fun/train_lora.py`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/VideoX-Fun/scripts/cogvideox_fun/README_TRAIN_LORA.md`
- `/scratch/project/prj-02-phai-lab/lulin/longtail/VideoX-Fun/videox_fun/data/dataset_image_video.py`

## Short answer

Yes, they are different in important ways.

Your current TrajectoryCrafter finetune script is not just "another way to train CogVideoX-Fun." It is a task-specific rig-conditioned training pipeline for your own multi-view driving data. It already trains a video generation model on your data, but it trains a more specialized model than the generic `VideoX-Fun` training scripts.

If your goal is:

- train a generic text/image-to-video generator on your data:
  `VideoX-Fun` style training is the closer match.
- train the current cross-view / rig-conditioned / geometry-aware model:
  your current TrajectoryCrafter script is the right one.

## Main differences

### 1. Data format is fundamentally different

`VideoX-Fun` expects a generic dataset like:

- video or image files
- a metadata json/csv
- each sample has at least:
  - `file_path`
  - `text`
  - `type`

This is visible in:

- `VideoX-Fun/README.md`
- `VideoX-Fun/videox_fun/data/dataset_image_video.py`

Its dataset loader reads one image/video plus text caption, then does generic crop / resize / frame sampling.

Your current TrajectoryCrafter path expects:

- `by_uuid/<uuid>/...`
- front rectified video
- target camera video
- timestamps
- camera intrinsics
- sensor extrinsics
- lidar alignment
- full-sequence lidar or DepthCrafter depth priors

This is visible in:

- `TrajectoryCrafter/training/dataset_rig_stage1.py`
- `TrajectoryCrafter/training/rig_parquet.py`

So `VideoX-Fun` consumes "captioned videos."
Your current script consumes "structured multi-view driving episodes with geometry."

### 2. The training objective is different

`VideoX-Fun` base training is generic DiT training for text/image/video generation.

Its examples use:

- `train_mode="inpaint"` or normal mode
- prompt/caption conditioning from dataset text
- standard diffusion training over image/video latents

Your current TrajectoryCrafter training objective is much more specialized:

- source front-view frames
- target camera frames
- warp render
- warp mask
- front-depth prior from lidar or DepthCrafter
- target camera prompt synthesized from camera identity

In `TrajectoryCrafter/training/forward_stage1.py`, the model uses:

- `reference_latents`
- `inpaint_latents`
- target-camera prompts like
  `"driving scene viewed from {camera_name} camera"`

That means your current training is not "plain video generation."
It is closer to:

- view-conditioned video generation
- geometry-guided video generation
- rig-conditioned video prediction

### 3. The model being updated is different

`VideoX-Fun` uses the generic CogVideoX transformer path and lets you choose trainable modules by string match, for example:

- `ff.net`
- `attn2`
- `proj_out`
- positional modules

This is visible in:

- `VideoX-Fun/scripts/cogvideox_fun/train.py`

Its LoRA path is also conventional:

- inject LoRA into chosen attention / FFN modules
- train LoRA adapters only

This is visible in:

- `VideoX-Fun/scripts/cogvideox_fun/train_lora.py`

Your current TrajectoryCrafter path does something narrower:

- it freezes almost everything
- only trains:
  - `ref_patch_embed`
  - `perceiver_cross_attention`

This is visible in:

- `TrajectoryCrafter/training/freeze.py`

So your current finetune is designed to preserve the base CogVideoX-Fun model while learning the extra rig/cross-view conditioning path.

### 4. Your current script uses explicit geometry priors; VideoX-Fun does not

Your current B0 path supports:

- `prior-mode lidar`
- `prior-mode depthcrafter`
- `prior-mode mixed`

and reads from:

- `lidar_cache_root`
- `depthcrafter_cache_root`

This is visible in:

- `TrajectoryCrafter/training/train_stage1.py`
- `TrajectoryCrafter/training/dataset_rig_stage1.py`

`VideoX-Fun` does have separate control-model training code, but its default `train.sh` is not wired to your current lidar + DepthCrafter mixed-prior dataset structure.

So if you switch directly to their default training script, you are not just changing launch tooling. You are dropping the exact conditioning scheme that your current project is built around.

### 5. Launch / scaling stack is different

`VideoX-Fun` training is organized around:

- `accelerate launch`
- optional DeepSpeed Zero-2 / Zero-3
- optional FSDP

Your current TrajectoryCrafter training is organized around:

- `torchrun`
- custom DDP setup
- custom sbatch wrappers

This difference matters less than the data/objective mismatch, but it does affect:

- checkpoint format
- resume behavior
- optimizer / state sharding
- how multi-node jobs are launched

## Why you should not blindly switch to their script

If you run `VideoX-Fun/scripts/cogvideox_fun/train.sh` directly on your current data workflow, you would need to first convert your data into their expected format:

- flat video/image files
- metadata json/csv
- text caption per sample

That conversion would lose or ignore the key parts of your current setup:

- multi-view camera pairing
- per-sample target camera identity
- calibration-aware geometry
- warp render / warp mask
- lidar prior
- DepthCrafter prior

So the result would be a different training problem.

You would still be training a video model on your data, but not the same model behavior you are currently targeting.

## Why your current script exists

Your current script is doing something `VideoX-Fun` does not give you out of the box:

- start from a CogVideoX-Fun-style video backbone
- keep most of the generator stable
- add a rig-aware cross-view conditioning path
- supervise on your own multi-view driving data
- optionally use mixed lidar / DepthCrafter priors

That is exactly why your current training code is more custom and more "opinionated" than the upstream `VideoX-Fun` scripts.

## So what should you use?

### Use your current TrajectoryCrafter finetune if:

- you want the model to learn from your structured driving data
- you care about cross-view prediction
- you want to use calibration / warp / depth priors
- you want a model specialized for your rig setup

This is the best match for your current project.

### Use VideoX-Fun training if:

- you want a more generic caption-conditioned video generator
- you are okay converting your dataset to plain `video + caption` format
- you do not need your current explicit rig-conditioning path
- you want to train either:
  - a generic base model
  - a generic LoRA

This is a different project target.

## My recommendation

For your current goal, I would not replace the current TrajectoryCrafter finetune script with the upstream `VideoX-Fun` training script.

Reason:

- you are not just trying to "train any video generator on our data"
- you are trying to train a video generator that uses your multi-view driving structure and priors
- your current script already preserves that structure

If your real goal changes to:

- "train a generic video generation baseline on our data and compare against the rig-aware version"

then it would make sense to add a separate `VideoX-Fun` style baseline experiment. But that should be treated as a new baseline branch, not a replacement for the current TrajectoryCrafter training path.

## Practical bottom line

You are already training a video generation model on your own data.

But:

- `VideoX-Fun` trains a generic video generator
- your current TrajectoryCrafter code trains a geometry-aware rig-conditioned generator

Those are related, but not interchangeable.

## Suggested next step

If you want, the next useful comparison is not "replace our script with theirs."

It is:

1. keep the current TrajectoryCrafter finetune as the main path
2. build a small `VideoX-Fun` baseline dataset from your data
3. train a small upstream-style LoRA or base finetune
4. compare:
   - generic baseline
   - rig-conditioned TrajectoryCrafter finetune

That would tell you whether your custom conditioning is buying you something real.
