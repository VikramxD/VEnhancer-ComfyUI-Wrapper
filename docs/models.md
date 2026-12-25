# Choosing a model

The names here are those of the API. The [ComfyUI nodes](comfyui.md#load-video-upscaler) offer the same models, some with other weights and settings.

Start with `flashvsr-plus`, the default in the API. Change model when you have a reason to:

| Your footage or goal | Try |
| --- | --- |
| Most videos, including AI-generated clips | `flashvsr-plus` |
| Fast motion that loses detail | `flashvsr-plus` with `"motion": "high"`, which is slower |
| Speed matters most | `recavsr` |
| A final render where detail matters more than time | `kandinsky-vsr` |
| Long shots where texture must stay the same | `relayvsr` |
| Damaged, old or heavily compressed video | `seedvr2-3b`, then `seedvr2-7b` if 3B is not enough |
| A 16 to 24 GB GPU | [Smaller weights](#smaller-gpus) of the models above |
| A very small GPU, or a simple and predictable result | `realesrgan` |
| Checking the pipeline, or a baseline to compare with | `lanczos` |

This advice follows how the models are built and what their authors say. They have not been compared in this repository yet. Run a short clip through two of them before you commit to a long job.

## What each model needs

This table is for the API. For ComfyUI, see [where the weights go](comfyui.md#where-the-weights-go).

| Model | Download | Largest output | Default GPUs on Modal | Licence |
| --- | --- | --- | --- | --- |
| `flashvsr-plus` | 7.0 GB | 8.4 megapixels | L40S, A100 40 GB | Apache-2.0 |
| `relayvsr` | 10.2 GB | 8.4 megapixels | L40S, A100 40 GB | Apache-2.0 |
| `recavsr` | 10.8 GB | 8.4 megapixels | L40S, A100 40 GB | Apache-2.0 |
| `recavsr-int8` | 6.5 GB | 8.4 megapixels | A10 | Apache-2.0 |
| `kandinsky-vsr` | 17.5 GB | 8.4 megapixels | L40S, A100 40 GB | MIT |
| `kandinsky-vsr-q8` | 12.3 GB | 8.4 megapixels | A10 | MIT |
| `seedvr2-3b` | 7.3 GB | 3.7 megapixels | L40S, A100 80 GB | Apache-2.0 |
| `seedvr2-7b` | 17.0 GB | 3.7 megapixels | L40S, A100 80 GB | Apache-2.0 |
| `seedvr2-3b-q8` | 4.2 GB | 3.7 megapixels | A10 | Apache-2.0 |
| `seedvr2-7b-q4` | 5.3 GB | 3.7 megapixels | A10 | Apache-2.0 |
| `realesrgan` | 0.07 GB | 8.4 megapixels | A10, L4 | BSD-3-Clause |
| `vividface` | 3.3 GB, plus 11 GB once | same as its input | A10, L4 | Apache-2.0 |
| `rife` | 0.02 GB | same as its input | A10, L4 | MIT |

- 8.4 megapixels fits 3840x2160, and 3.7 fits 2560x1440. The limit counts pixels, so vertical video works too.
- Every upscaler goes up to 4x. A job that asks for more is refused with the largest size that fits.
- The default GPUs are estimates. [Change them](../serving/README.md#settings) once you have measured.
- `vividface` downloads an 11 GB text encoder once, keeps one small file made from it, and discards the rest.

## Smaller GPUs

These are the same models with their weights stored in 8 or 4 bits. Nothing was retrained. In the API they are models of their own, and by default they run on an A10 with 24 GB, which costs about half as much per second as the L40S.

| Model | What is smaller | What its publisher measured |
| --- | --- | --- |
| [`recavsr-int8`](https://huggingface.co/paralaif/ReCaVSR-comfy-int8-convrot) | Transformer: 6.3 GB instead of 10.6 GB | 36 s instead of 59 s for 45 frames to 1952x3320 on an RTX 5060 Ti 16 GB, in ComfyUI. 40.3 dB PSNR against the full weights |
| [`kandinsky-vsr-q8`](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-GGUF) | Transformer: 1.5 GB instead of 3.2 GB. VAE: 3.5 GB instead of 7.0 GB | 21.9 GiB peak instead of 25.8, at the same speed. 16.3 GiB with offloading, at less than half the speed |
| [`seedvr2-3b-q8`](https://huggingface.co/AInVFX/SeedVR2_comfyUI) | Transformer: 3.7 GB instead of 6.8 GB | Nothing published |
| [`seedvr2-7b-q4`](https://huggingface.co/AInVFX/SeedVR2_comfyUI) | Transformer: 4.8 GB instead of 16.5 GB | Nothing published. Four bits lose more detail than eight |

**None of this has been measured here**, and these files have not run on a GPU from this repository. Compare a short clip with the full model before a long job.

- On GPUs with less than 30 GB, Kandinsky VSR and SeedVR2 also keep each network in host memory until its turn, and SeedVR2 works on fewer frames at a time. This saves memory and costs time. It applies to the full weights too.
- `recavsr-int8` is never compiled, so `VIDEOSERVE_RECAVSR_COMPILE` does not affect it. It needs an RTX 20 series card or newer, with NVIDIA driver 580 or newer.
- In ComfyUI, choose these as the `variant` of [the model](comfyui.md#smaller-gpus).

FlashVSR+ and RelayVSR have no such version in the API. FlashVSR+ is already small in GPU memory, because its 5.7 GB file is stored in 32 bits and runs in 16. RelayVSR needs most of its memory for its cache of earlier frames, which smaller weights do not change. Its ComfyUI version is already int8.

## Upscalers

### FlashVSR+

Restores video in a single diffusion step and processes it as a stream, so memory does not grow with the length of the clip. This project uses the Turbo variant. On GPUs with 40 GB or more, the whole model stays in GPU memory. On smaller ones, parts move to host memory between steps.

### RelayVSR

A large model restores keyframes and a small one carries their detail to the frames between. It always computes 4x and then resizes to the size you asked for, so asking for 2x does not make it cheaper. If 4x would be larger than 4K, the input is made smaller first.

### ReCaVSR

A streaming model that takes one diffusion step for every eight frames and remembers earlier ones, so memory does not grow with the length of the clip. It works at exactly the size you ask for, from 1x to 4x. [ReCaVSR](https://github.com/kopperx/ReCaVSR) was released in September 2026.

Its authors report 21 frames per second and 14.1 GiB of GPU memory at 1080p on an A100, with compiling turned on. **This was not measured here**, and compiling is off by default because it makes the first run slow. For long jobs, turn it on with `VIDEOSERVE_RECAVSR_COMPILE=1` when you deploy.

### SeedVR2

A diffusion model for restoration, in two sizes. It processes a group of frames at once, and the group gets smaller as the output gets larger. Frames are encoded and decoded in tiles, because 1080p does not fit on a 48 GB card in one piece. With tiles, groups of 21 frames at 1080p ran on an L40S (48 GB). The other group sizes are starting points.

### Real-ESRGAN

A GAN that treats every frame as a separate picture, in tiles. It needs the least memory. Nothing ties one frame to the next, so fine texture such as grass or fabric can flicker.

### Kandinsky VSR 2.0

[Kandinsky VSR 2.0](https://github.com/kandinskylab/kandinsky-video-sr) by Kandinsky Lab was released on 26 November 2026 under the MIT licence. The model itself upscales by 2x, 2.25x or 4x. You can ask for any size from 1x to 4x: the API uses the smallest of the three that is large enough, and then resizes. The video is encoded and split into overlapping tiles. Each tile is enlarged in latent space, refined in two diffusion steps and decoded, and the tiles are blended together. It was trained on 5-second clips at 24 fps, so the API runs longer footage in windows of up to 121 frames and cross-fades them.

The authors published these figures for one H100 with 80 GB, upscaling 121 frames from 864x480 to 1728x960 (2x) and 3456x1920 (4x). **They were not measured in this repository**, and they use a faster attention backend than the image here installs:

| Weights | Peak GPU memory | First run, 2x / 4x | Next runs, 2x / 4x |
| --- | --- | --- | --- |
| [Full, bf16](https://huggingface.co/kandinskylab/Kandinsky-6.0-VSR-2.0-distilled2steps-Diffusers) | 25.8 GiB | 134 / 219 s | 37.9 / 123.2 s |
| GGUF Q8_0, which is `kandinsky-vsr-q8` | 21.9 GiB | 120 / 210 s | 37.4 / 124.4 s |
| GGUF Q8_0 with offload | 16.3 GiB | 179 / 377 s | 88.2 / 286.8 s |

`kandinsky-vsr` uses the full weights. The first run includes loading the model. Source: the [Required Resources](https://github.com/kandinskylab/kandinsky-video-sr#required-resources) section of the project's README, read on 24 December 2026.

## Faces: VividFace

Off unless you ask for it. It runs after upscaling, follows each face through the shot, and restores up to 81 frames together so that detail does not flicker.

- `strength` is 0.7 by default. 1 replaces the face, and lower values keep more of the original.
- Faces whose crop is smaller than 64 pixels are left alone, and so are all but the 12 largest in a segment.
- The result can differ from the real person. Tell your users.

## Frame rate: RIFE 4.25

Give a target `fps` or a whole-number `factor`. The target must be at least the frame rate of the source, and at most 240. Frames are never blended across a shot cut.

## Models that were left out

VEnhancer has no licence file, so it is not included. Several face models allow only non-commercial use. [The list and the reasons](../serving/licenses/README.md#face-models-that-were-left-out)
