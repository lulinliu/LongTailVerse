# TrajectoryCrafter Finetune, Code Principle, and Pipeline Notes

This note is a practical code-reading summary for the public `TrajectoryCrafter` repository.

It focuses on three questions:

1. What the current public code is actually doing
2. What the end-to-end inference pipeline is
3. If we want to finetune it, what the most realistic path would be

The summary below is based on:

- the public repo code in this directory
- the released checkpoint structure under `checkpoints/`
- the ICCV 2025 paper `TrajectoryCrafter: Redirecting Camera Trajectory for Monocular Videos via Diffusion Models`

Important caveat:

- The public repo is inference-oriented.
- It does not ship a full training or finetuning entrypoint.
- So the finetuning part of this note is partly code-grounded inference and partly an implementation proposal based on the released model structure.

## 1. Executive Summary

TrajectoryCrafter takes a monocular video and a user-specified camera trajectory, then generates a new video that follows that trajectory while staying consistent with the original scene and motion.

At a high level, it does this in two stages:

1. Geometry stage:
   estimate video depth, lift the video into a coarse dynamic point cloud, then render that point cloud from the new camera path to get a rough target-view video and a visibility mask.
2. Generative stage:
   feed the rough rendered video, the mask, a short reference clip from the source video, and a text prompt into a conditional video diffusion model that repairs holes, fixes distortions, and produces the final output video.

The key design idea is:

- deterministic view change is handled by geometry and warping
- stochastic missing-content synthesis is handled by the diffusion model

That division is also exactly what the paper emphasizes.

## 2. What Is In The Public Repo

The main public entrypoint is:

- `inference.py`

The main runtime class is:

- `demo.py`

Core model files:

- `models/infer.py`
- `models/pipeline_trajectorycrafter.py`
- `models/crosstransformer3d.py`
- `models/autoencoder_magvit.py`
- `models/utils.py`

External pretrained components used by this repo:

- `checkpoints/DepthCrafter`
- `checkpoints/stable-video-diffusion-img2vid`
- `checkpoints/CogVideoX-Fun-V1.1-5b-InP`
- `checkpoints/blip2-opt-2.7b`
- `checkpoints/TrajectoryCrafter`

The public repo clearly contains full inference code, but not a full public training pipeline. Evidence:

- `README.md` documents setup, checkpoint download, CLI inference, and Gradio demo, but no training command.
- There is no public `train.py`, trainer, dataset loader, or distributed training launcher for TrajectoryCrafter itself.
- `requirements.txt` includes `accelerate` and `deepspeed`, which suggests training existed internally, but the training entrypoint was not released.
- `models/crosstransformer3d.py` still contains training-oriented hooks such as `is_train_cross`, trainable cross-attention modules, and a small `__main__` test block. That is the strongest clue for how finetuning was likely structured.

So the right mental model is:

- inference is complete
- finetuning must be reconstructed from the model structure

## 3. End-to-End Inference Pipeline

## 3.1 CLI and high-level control

`inference.py` defines the runtime arguments:

- input video path
- output directory
- camera trajectory control
- diffusion checkpoint paths
- depth checkpoint paths
- denoising steps and guidance scales

Then it instantiates `TrajCrafter(opts)` from `demo.py` and dispatches to one of:

- `infer_gradual`
- `infer_direct`
- `infer_bullet`
- `infer_zoom`

These are not different models. They are different ways of defining the target camera motion and conditioning clip.

## 3.2 Caption / text condition

Inside `TrajCrafter.__init__` in `demo.py`:

- `AutoProcessor` and `Blip2ForConditionalGeneration` are loaded from `opts.blip_path`

Then `get_caption(...)`:

1. takes a frame from the input video
2. runs BLIP2 captioning
3. appends `opts.refine_prompt`

This gives a text prompt used by the video diffusion model.

So text is not the main source of trajectory control. It is more like a semantic content prior.

## 3.3 Depth estimation stage

Depth is handled by `DepthCrafterDemo` in `models/infer.py`.

It loads:

- a DepthCrafter UNet from `opts.unet_path`
- the Stable Video Diffusion image-to-video backbone from `opts.pre_train_path`

Then `infer(...)`:

1. runs the DepthCrafter pipeline on the input video
2. averages the 3-channel depth output into a single channel
3. normalizes depth over the whole sequence
4. rescales it into the depth convention used by the warping code
5. clips to `[near, far]`

Output:

- per-frame depth maps for the source video

## 3.4 Camera trajectory and geometry stage

Trajectory utilities live in `models/utils.py`.

Important pieces:

- `generate_traj_specified(...)`
- `generate_traj_txt(...)`
- `Warper.forward_warp(...)`

`demo.py` uses `get_poses(...)` or `get_poses_f(...)` to build:

- source pose `pose_s`
- target pose `pose_t`
- camera intrinsics `K`

Then for each frame it calls `Warper.forward_warp(...)` to warp the source frame into the target view using depth plus camera transforms.

This produces:

- `cond_video`: rough point-cloud render / warped video in the target viewpoint
- `cond_masks`: visibility / hole mask

These are the geometric conditions for the diffusion model.

This part is crucial:

- the warped renders already encode the desired trajectory
- the diffusion model mostly has to repair artifacts, occlusions, missing regions, and inconsistent appearance

## 3.5 Reference-video branch

In `demo.py`, the source video is also converted into a short reference clip:

- usually `frames_ref = frames[:, :, :10, :, :]`

This is passed to the diffusion pipeline as `reference=frames_ref`.

So the model is not conditioned only on the rough render.
It also sees a short clean clip from the original source video.

This matches the paper's dual-stream idea:

- one branch for explicit geometry / view transformation
- one branch for source-video appearance and temporal consistency

## 3.6 Diffusion stage

`setup_diffusion(...)` in `demo.py` builds the generative stack:

- transformer: `CrossTransformer3DModel`
- VAE: `AutoencoderKLCogVideoX`
- text encoder: T5 from CogVideoX-Fun
- scheduler: DDIM / Euler / DPM++ / PNDM variants
- top-level pipeline: `TrajCrafter_Pipeline`

The main denoising loop is in `models/pipeline_trajectorycrafter.py`.

Conceptually it does this:

1. Encode the prompt with T5
2. Encode the reference clip with the VAE into `ref_latents`
3. Encode the warped target-view video into initial latents
4. Convert the mask and masked video into inpainting latents
5. Add diffusion noise
6. Repeatedly denoise with the custom transformer:
   - `hidden_states`: noisy video latents
   - `encoder_hidden_states`: text tokens
   - `inpaint_latents`: warped render and mask-derived condition
   - `cross_latents`: reference video latents
7. Decode final latents back to RGB video with the VAE

The practical interface is:

- `video=` means rough target-view render
- `mask_video=` means invalid / hole regions
- `reference=` means source-video appearance reference

## 4. Core Model Principle

The paper's central idea is a dual-stream conditional video diffusion model.

The public code maps to that idea quite directly.

## 4.1 Base model lineage

TrajectoryCrafter is built on top of a CogVideoX-style video diffusion stack:

- text encoder: T5
- VAE: video latent autoencoder
- transformer: video DiT / latent transformer
- scheduler: diffusion denoiser scheduler

The repo uses the local checkpoint:

- `checkpoints/CogVideoX-Fun-V1.1-5b-InP`

as the base generative prior.

## 4.2 What TrajectoryCrafter changes

The custom part is mainly the transformer and the way conditions are injected.

The file:

- `models/crosstransformer3d.py`

defines `CrossTransformer3DModel`.

Its forward signature is very revealing:

- `hidden_states`: noisy latents
- `encoder_hidden_states`: text embeddings
- `inpaint_latents`: render + mask branch
- `cross_latents`: reference-video branch

Inside `forward(...)`:

1. noisy latents are concatenated with `inpaint_latents`
2. those tokens go through the main patch embedding and standard transformer blocks
3. if `is_train_cross=True`, reference latents are separately patch-embedded
4. at fixed intervals, extra Perceiver-style cross-attention blocks inject information from the reference branch into the main latent stream

This is the most important architectural fact for finetuning.

It means the model is structurally split into:

- inherited backbone blocks from the base video diffusion model
- added cross-reference modules that adapt the base model for trajectory-conditioned generation

## 4.3 Why this architecture makes sense

The geometric branch alone is not enough because warping from monocular depth creates:

- holes
- stretching
- disocclusion artifacts
- temporal inconsistency

The diffusion model fixes those issues, but if it only saw text plus warped frames, it could drift away from the source video.

The reference branch helps anchor:

- identity / appearance
- texture
- lighting
- motion coherence
- temporal consistency

So the rough mental split is:

- warp branch tells the model where the camera moved
- reference branch tells the model what the world should still look like

## 5. What The Public Checkpoint Suggests About Training

The released transformer config at `checkpoints/TrajectoryCrafter/config.json` shows:

- `_class_name: CrossTransformer3DModel`
- `is_train_cross: true`
- `in_channels: 33`
- `cross_attn_in_channels: 16`

This strongly suggests the released checkpoint is not a plain base CogVideoX transformer.
It is a modified transformer trained with:

- extra inpainting-like input channels
- extra cross-attention reference conditioning

Interpretation:

- latent video channels are 16
- the extra 17 channels likely come from mask plus masked / rendered latent conditioning
- the reference branch is injected through trainable cross-attention modules

That is why the cleanest finetune target is the custom transformer, especially the added cross-conditioning pieces.

## 6. Does The Public Repo Already Support Finetuning?

Short answer:

- not as a runnable public training pipeline

Longer answer:

- the model code is finetune-able
- the training scaffolding is not released

What is missing today:

- a dataset class for paired training samples
- a collate function
- a noise-prediction training loop
- optimizer / scheduler setup
- checkpoint save / resume logic
- distributed training launcher
- validation code

What is already there and reusable:

- model definition
- forward pass structure
- conditioning interfaces
- pretrained checkpoints
- geometry preprocessing logic

So if we want finetuning, we need to implement a new training stack around the existing model.

## 7. Recommended Finetuning Strategy

If the goal is to adapt TrajectoryCrafter to a new visual domain or a custom video distribution, I would recommend three levels of finetuning, in this order:

## 7.1 Option A: finetune only the added cross-conditioning modules

Recommended default.

Train:

- the Perceiver-style cross-attention modules
- optionally the reference patch embed
- optionally a small subset of nearby projection layers

Freeze:

- VAE
- T5 text encoder
- BLIP2 captioner
- DepthCrafter
- most of the main video transformer backbone

Why this is the best first try:

- lowest VRAM cost
- lowest risk of destroying the pretrained video prior
- most aligned with the repository's custom architecture
- best for small or medium custom datasets

This is the closest thing to a "parameter-efficient TrajectoryCrafter finetune".

## 7.2 Option B: finetune the whole custom transformer

Train:

- full `CrossTransformer3DModel`

Freeze:

- VAE
- T5
- BLIP2
- DepthCrafter

Use this only if:

- you have a larger dataset
- you want stronger domain adaptation
- Option A is not enough

Cost:

- much higher memory
- much greater overfitting risk
- easier to damage motion quality and generalization

## 7.3 Option C: joint finetune geometry plus diffusion

Train:

- custom transformer
- maybe DepthCrafter or part of it

This is the least recommended first pass.

Reason:

- depth quality errors are real, but joint training makes the system much more unstable
- the public repo does not provide any joint training recipe
- debugging becomes much harder because geometry and generation errors get mixed together

Only consider this after a stable Option A or B baseline exists.

## 8. What Training Data Should Look Like

The ideal supervised training sample is:

- source monocular video clip `I_s`
- target-view ground-truth video clip `I_t`
- target camera trajectory / target pose sequence
- source depth or a way to estimate it
- reference clip from source video
- text prompt or caption

From the paper, the original method uses a hybrid dataset:

- web-scale monocular videos
- static multi-view datasets
- a double-reprojection strategy to simulate target-view render conditions

The public repo does not provide that data curation pipeline, so in practice you would choose one of the following:

### Scenario 1: you already have paired source-target videos

Best case.

For each training sample:

1. take a source clip
2. compute or load source depth
3. render source frames to the target trajectory with the warper
4. build `cond_video` and `cond_masks`
5. use the real target video as the training target

This is the cleanest supervised setup.

### Scenario 2: you only have monocular videos

Most realistic but weaker.

You can approximate the paper's spirit:

1. estimate depth for the monocular clip
2. create a synthetic novel view with reprojection
3. possibly reproject back or use self-consistency style pairing
4. train the model to reconstruct a pseudo-target or a held-out frame sequence

This is feasible, but noisier and more engineering-heavy.

### Scenario 3: you only want domain adaptation, not full retraining

Also realistic.

Use your domain videos and keep the supervision simple:

- source clip
- generated warp condition
- original clip as reconstruction target under mild or near-identity trajectory perturbations

This will not fully reproduce the paper's training regime, but it is a workable adaptation recipe for a custom domain.

## 9. Suggested Training Objective

The most natural objective is standard diffusion noise prediction on target video latents.

Per batch:

1. Build the text prompt
   - use ground-truth text if available
   - otherwise use BLIP2 caption or precomputed captions
2. Build geometry condition
   - source frames
   - estimated depth
   - target poses
   - warped target-view render
   - mask
3. Build reference clip
   - first `k` clean source frames, for example 10
4. Encode target video into VAE latents
5. Sample timestep `t`
6. Add Gaussian noise to target latents
7. Run transformer with:
   - noisy target latents as `hidden_states`
   - text embeddings
   - inpaint / warp condition latents
   - reference video latents
8. Predict noise
9. Use MSE loss between predicted and true noise

That is the most direct training loop because it matches the inference-time denoising path already implemented in `TrajCrafter_Pipeline`.

Potential optional losses:

- reconstruction loss in RGB space after decode
- perceptual loss
- masked-region-weighted loss
- temporal consistency loss

But the first runnable version should stay simple:

- diffusion noise MSE only

## 10. Minimal Practical Finetune Plan

If I had to add finetuning to this repo with minimal risk, I would implement it in this order:

### Stage 1: build a frozen-model training pipeline

Create:

- `train.py`
- `train_dataset.py`
- `train_utils.py`

First goal:

- load one batch
- build geometry conditions
- run the model forward
- compute diffusion loss

No finetuning yet, just a forward-only sanity pass.

### Stage 2: train only the cross modules

Enable gradients only for:

- `perceiver_cross_attention`
- `ref_patch_embed`
- maybe a very small set of surrounding projection layers

Keep everything else frozen.

This is the best balance between feasibility and benefit.

### Stage 3: add validation

For validation:

- run one fixed prompt / trajectory / source clip
- save rendered condition video
- save final generated video
- compare visual consistency over training

This matters more than a fancy scalar metric at the beginning.

### Stage 4: decide whether full transformer finetuning is needed

Only escalate if:

- the adapted domain still drifts in appearance
- the cross-only finetune underfits

## 11. What I Would Freeze vs Train

Recommended initial freeze plan:

- Freeze: BLIP2 captioner
- Freeze: T5 text encoder
- Freeze: video VAE
- Freeze: DepthCrafter
- Freeze: main CogVideoX backbone blocks
- Train: reference-conditioning modules in `CrossTransformer3DModel`

Why:

- BLIP2 and T5 are not the bottleneck for viewpoint control
- VAE retraining is expensive and unnecessary for most domain adaptation
- DepthCrafter errors matter, but are a separate problem
- the custom cross-conditioning branch is the place most specific to TrajectoryCrafter's task

## 12. Where The Public Code Hints At Trainable Parts

The strongest hints are in `models/crosstransformer3d.py`:

- `is_train_cross`
- `ref_patch_embed`
- `perceiver_cross_attention`
- `cross_attn_interval`

There is also a useful clue in the bottom `__main__` block:

- it instantiates a model with `is_train_cross=True`
- it freezes parameters in a test snippet
- it creates dummy `cross_latents`

That is not a full training script, but it strongly suggests how the authors expected this model to be adapted.

## 13. Plain-English Code Flow

If you want the shortest possible explanation of the repo:

1. Read video frames
2. Caption the scene with BLIP2
3. Estimate video depth with DepthCrafter
4. Define a target camera path
5. Warp source frames into rough target views using depth plus poses
6. Turn rough views and masks into inpainting conditions
7. Encode a short reference clip from the source video
8. Run a custom CogVideoX-like diffusion model that sees:
   - text
   - rough target-view renders
   - masks
   - source-video reference latents
9. Decode the final video

That is the whole system.

## 14. Practical Risks When Finetuning

The main failure modes are likely to be:

- overfitting small datasets and losing motion realism
- training on poor pseudo-geometry, causing the model to learn wrong correspondences
- destabilizing the pretrained video prior by updating too much of the backbone
- mismatch between training trajectory distribution and test-time trajectories
- poor captions introducing semantic drift

So the safest rule is:

- keep the base video model mostly frozen first
- treat the custom conditioning path as the primary adaptation target

## 15. Bottom Line

TrajectoryCrafter is best understood as:

- a geometry-guided video inpainting / view-redirection system built on top of a pretrained video diffusion model

Its public pipeline is already complete for inference:

- depth estimation
- camera-path-driven warp rendering
- dual-stream conditional diffusion generation

Its public finetuning story is not complete as code, but the architecture strongly suggests the intended adaptation strategy:

- keep the pretrained video prior mostly fixed
- finetune the added reference-conditioning / cross-attention path first
- only move to full-transformer finetuning if necessary

If you want to actually implement finetuning in this repo, the first concrete engineering step is to write a training loop that reproduces the exact conditioning interface already used by `TrajCrafter_Pipeline.__call__`.

