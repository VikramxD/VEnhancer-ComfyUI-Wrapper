<div align="center">

# VEnhancer ComfyUI Wrapper

**Open-source video upscaling and post-production in one place.**<br>
Clean up, upscale, restore faces, raise the frame rate, grade and export, from ComfyUI or through your own API on Modal.

[![ComfyUI](https://img.shields.io/badge/ComfyUI-custom_nodes-2b7489)](#comfyui)
[![Modal](https://img.shields.io/badge/Modal-serverless_API-3fb950)](serving/README.md)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-3776ab)](serving/pyproject.toml)
[![Licence: MIT](https://img.shields.io/badge/licence-MIT-blue)](LICENSE)

[Quick start](#quick-start) · [Models](#models) · [Recipes](docs/recipes.md) · [API guide](serving/README.md) · [Architecture](docs/architecture.md) · [Troubleshooting](docs/troubleshooting.md)

</div>

> [!IMPORTANT]
> **Early release.** The API and its pipeline pass their tests on CPU, with stand-ins for the AI models. No model has been run on a GPU from this repository yet, and the API has not been deployed yet. See [what has been checked](#project-status).

## What it does

One job can use any of these steps, in this order. Every step is optional.

| Step | What you can do | With |
| --- | --- | --- |
| **Prepare** | Deinterlace, denoise, stabilise, convert HDR to SDR | FFmpeg |
| **Upscale** | Up to 4x, and up to 4K depending on the model | FlashVSR+, RelayVSR, SeedVR2, Real-ESRGAN |
| **Restore faces** | Follow each face through a shot and restore many frames together | VividFace |
| **Interpolate** | Raise the frame rate, up to 240 fps, without blending across shot cuts | RIFE 4.25 |
| **Finish** | Deband, sharpen, apply a LUT, add grain, set loudness | FFmpeg |
| **Export** | H.264, H.265, AV1 or ProRes, in 8 or 10 bits | FFmpeg |

```mermaid
flowchart LR
    A[Source video] --> B[Prepare]
    B --> C{Split at<br>shot cuts}
    C --> D1[GPU: segment 1]
    C --> D2[GPU: segment 2]
    C --> D3[GPU: segment n]
    D1 --> E[Join]
    D2 --> E
    D3 --> E
    E --> F[Finish and export]
```

Upscaling, face restoration and interpolation each run this way. On Modal, segments of a long video run in parallel on separate GPUs, and the GPUs shut down when there is no work. [How it works](docs/architecture.md)

## Quick start

### Your own API on Modal

You need a [Modal account](https://modal.com). Building, storage and jobs are billed to it. `VIDEOSERVE_MAX_GPUS=1` keeps a first test to one GPU per model, and a [workspace budget](https://modal.com/docs/guide/budgets) caps what you can spend.

```bash
git clone https://github.com/VikramxD/VEnhancer-ComfyUI-Wrapper
cd VEnhancer-ComfyUI-Wrapper/serving
pip install -e ".[modal]"
modal setup

export VIDEOSERVE_KEY=$(openssl rand -hex 24)
modal secret create videoserve \
  VIDEOSERVE_API_KEYS=$VIDEOSERVE_KEY \
  VIDEOSERVE_WEBHOOK_SECRET=$(openssl rand -hex 24)

modal run modal_app.py::download --models flashvsr-plus
VIDEOSERVE_MAX_GPUS=1 modal deploy modal_app.py
```

The last command prints the address of your API. Send it a video:

```bash
curl https://YOUR-WORKSPACE--videoserve-api.modal.run/v1/jobs \
  -H "Authorization: Bearer $VIDEOSERVE_KEY" \
  -H "Content-Type: application/json" \
  -d '{"source": {"url": "https://example.com/input.mp4"}, "upscale": {"scale": 2}}'
```

The [API guide](serving/README.md) covers uploads, job status, downloads, webhooks, settings and cost.

### On your own machine

The same pipeline runs from the command line. This example needs FFmpeg but no GPU, because `lanczos` is a plain resize:

```bash
cd VEnhancer-ComfyUI-Wrapper/serving
pip install -e .
videoserve input.mp4 output.mp4 --model lanczos --scale 2
```

The AI models also need a CUDA GPU and [some more setup](serving/README.md#run-on-your-own-machine).

### ComfyUI

> [!WARNING]
> The nodes are being rebuilt for current ComfyUI. The ones in the repository today support only VEnhancer, and their pinned packages conflict with current ComfyUI, so do not install them into a working setup.

The install steps, the node reference and example workflows will be added here with the new nodes.

## Models

| Model | Choose it for | Limit | Licence |
| --- | --- | --- | --- |
| **FlashVSR+** (default) | Most videos. One diffusion step, made for streaming | 4K | Apache-2.0 |
| **RelayVSR** | Stable texture over long shots | 4K | Apache-2.0 |
| **SeedVR2 3B** and **7B** | Damaged or heavily compressed footage | 2560x1440 | Apache-2.0 |
| **Real-ESRGAN** | A smaller GPU. Works frame by frame, so fine texture can flicker | 4K | BSD-3-Clause |
| **VividFace** | Faces, after upscaling | 12 faces per segment | Apache-2.0 |
| **RIFE 4.25** | Frame rate | 240 fps | MIT |

"Choose it for" follows each model's design and its authors' descriptions, not a comparison made here. [Choosing a model](docs/models.md) has download sizes, default GPUs and more detail.

### Being added: 2026 models

> [!NOTE]
> These two are in progress and cannot be selected in the API or the nodes yet.

| Model | What it adds | Scales | Licence |
| --- | --- | --- | --- |
| **[Kandinsky VSR 2.0](https://github.com/kandinskylab/kandinsky-video-sr)** (November 2026) | The quality option: two diffusion steps over overlapping tiles, for clips up to 15 seconds | 2x, 2.25x, 4x | MIT |
| **[ReCaVSR](https://github.com/kopperx/ReCaVSR)** (September 2026) | A fast streaming upscaler | To be confirmed | Apache-2.0 |

Kandinsky VSR trades speed for quality. [The authors' own timings](docs/models.md#kandinsky-vsr-20) are in the model guide.

## Results

There are no sample clips or measurements yet, because no model has run on a GPU here. [Results](docs/results.md) says what will be published and how to measure it.

<!--
RESULTS GO HERE. Replace the paragraph above once real runs exist:
1. One before/after clip per upscaler, all from the same source. Upload the clips by dragging them into a GitHub comment or release.
2. The summary table from docs/results.md.
Do not add output that did not come from this repository.
-->

## Project status

| Part | State |
| --- | --- |
| Pipeline, export formats, HTTP API | Tested on CPU |
| Model adapters | Tested on CPU with stub networks or random weights |
| Real weights, GPU speed, memory use, quality | **Not tested yet** |
| Modal images and deployment | **Not tested yet** |
| Kandinsky VSR 2.0 and ReCaVSR | Being added |
| ComfyUI nodes | Being rebuilt |

## Documentation

| Page | For |
| --- | --- |
| [API guide](serving/README.md) | Deploying to Modal, every route and setting, cost |
| [Choosing a model](docs/models.md) | Which model to use, and what each one needs |
| [Recipes](docs/recipes.md) | Ready-made jobs for old footage, AI video, faces, masters and more |
| [Architecture](docs/architecture.md) | How a job is split, run, resumed and joined |
| [Troubleshooting](docs/troubleshooting.md) | What an error means and what to do |
| [Results](docs/results.md) | How to measure speed and quality |
| [Contributing](CONTRIBUTING.md) | Running the tests and adding a model |

## Responsible use

These models invent plausible detail. A restored face can differ from the real person, and restored text or number plates can be wrong. Do not use the output to identify anyone or as evidence. Process only footage that you have the right to use.

## Licence

The code of this repository is under the [MIT licence](LICENSE).

The models keep their own licences, listed with credits in [serving/licenses](serving/licenses/README.md). All the models in the API allow commercial use. No weights are stored in this repository. The MIT licence does not cover the linked VEnhancer code, which has no licence file.

## Credits

This project builds on the work of the authors of [FlashVSR+](https://github.com/OpenImagingLab/FlashVSR_Plus), [RelayVSR](https://github.com/kopperx/RelayVSR), [SeedVR2](https://huggingface.co/ByteDance-Seed/SeedVR2-3B), [Kandinsky VSR](https://github.com/kandinskylab/kandinsky-video-sr), [ComfyUI-SeedVR2](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler), [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), [VividFace](https://github.com/shulianz/VividFace), [Wan2.1](https://github.com/Wan-Video/Wan2.1) and [RIFE](https://github.com/hzwer/Practical-RIFE). If you publish research that uses a model, cite its authors.

It started as a wrapper for [VEnhancer](https://github.com/Vchitect/VEnhancer) by Jingwen He and others ([paper](https://arxiv.org/abs/2407.07667)), which gave it its name.
