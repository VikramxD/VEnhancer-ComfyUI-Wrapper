<p align="center">
  <img src="docs/assets/hero.svg" alt="Video Upscaling Suite" width="100%">
</p>

<h3 align="center">Open-source video upscaling and post-production in one place</h3>

<p align="center">
  Clean up, upscale, restore faces, raise the frame rate, grade and export.<br>
  In ComfyUI, or through your own API on Modal.
</p>

<p align="center">
  <a href="#comfyui"><img alt="ComfyUI custom nodes" src="https://img.shields.io/badge/ComfyUI-custom_nodes-E3C93C?style=for-the-badge&labelColor=12141A"></a>
  <a href="serving/README.md"><img alt="Modal serverless API" src="https://img.shields.io/badge/Modal-serverless_API-46B45A?style=for-the-badge&labelColor=12141A"></a>
  <a href="serving/pyproject.toml"><img alt="Python 3.10+" src="https://img.shields.io/badge/python-3.10+-3FBFC4?style=for-the-badge&labelColor=12141A"></a>
  <a href="LICENSE"><img alt="Licence: MIT" src="https://img.shields.io/badge/licence-MIT-C65BB4?style=for-the-badge&labelColor=12141A"></a>
</p>

<p align="center">
  <a href="#quick-start"><b>Quick start</b></a> ·
  <a href="#models"><b>Models</b></a> ·
  <a href="docs/comfyui.md"><b>Nodes</b></a> ·
  <a href="docs/recipes.md"><b>Recipes</b></a> ·
  <a href="serving/README.md"><b>API guide</b></a> ·
  <a href="docs/architecture.md"><b>Architecture</b></a> ·
  <a href="docs/troubleshooting.md"><b>Troubleshooting</b></a>
</p>

> [!IMPORTANT]
> **Early release.** All six upscalers have run with their full weights on a 48 GB GPU, through this project's pipeline. The ComfyUI nodes, the smaller weights, face restoration and frame interpolation have only been tested on CPU, and the API has not been deployed yet. See [what has been checked](#project-status).

## News

- **December 2026:** [Kandinsky VSR 2.0](#kandinsky-vsr-20) and [ReCaVSR](docs/models.md#recavsr) join the API.
- **December 2026:** [Smaller weights](docs/models.md#smaller-gpus) for 16 to 24 GB GPUs, in the nodes and the API.
- **December 2026:** [New ComfyUI nodes](docs/comfyui.md) replace the old VEnhancer ones. One picker holds every upscaler.
- **December 2026:** New [API for Modal](serving/README.md), with face restoration, frame interpolation and finishing.

## What it does

<p align="center">
  <img src="docs/assets/pipeline.svg" alt="The steps of a job: prepare, upscale, faces, frame rate, finish, export" width="100%">
</p>

The API runs any of these steps in one job, in this order. The ComfyUI nodes cover upscaling, faces, frame rate and finishing.

| Step | What you can do | With |
| --- | --- | --- |
| **Prepare** | Deinterlace, denoise, stabilise, convert HDR to SDR | FFmpeg |
| **Upscale** | Up to 4x, and up to 4K depending on the model | FlashVSR+, ReCaVSR, RelayVSR, Kandinsky VSR 2.0, SeedVR2, Real-ESRGAN |
| **Faces** | Follow each face through a shot and restore many frames together | VividFace |
| **Frame rate** | Go up to 240 fps, without blending across shot cuts | RIFE, and FILM in ComfyUI |
| **Finish** | Deband, sharpen, apply a LUT, add grain, set loudness | FFmpeg |
| **Export** | H.264, H.265, AV1 or ProRes, in 8 or 10 bits | FFmpeg |

On Modal, a long video is split at shot cuts and its segments run in parallel on separate GPUs, which shut down when there is no work. [How it works](docs/architecture.md)

## Quick start

### ComfyUI

You need ComfyUI 0.46 or newer. In your ComfyUI folder, with its Python environment active:

```bash
cd custom_nodes
git clone https://github.com/VikramxD/VEnhancer-ComfyUI-Wrapper
cd VEnhancer-ComfyUI-Wrapper
python -m pip install -r requirements.txt
```

Restart ComfyUI, open **Templates**, and pick **Upscale a video** from this node pack. Missing weights are downloaded on the first run.

| Node | What it does |
| --- | --- |
| **Load Video Upscaler** | Picks the model: SeedVR2, RelayVSR, FlashVSR+, Real-ESRGAN or your own image upscaler |
| **Upscale Video** | Upscales a video of any length and keeps its sound |
| **Upscale Video Frames** | The same for a short clip that is already split into images |
| **Change Video Frame Rate** | Adds frames with RIFE or FILM |
| **Restore Video Faces** | Restores faces with VividFace. Experimental, needs extra packages |
| **Finish Video Frames** | Matches colours to the source, sharpens and adds grain |

[Every node, setting and model folder](docs/comfyui.md) · [Example workflows](example_workflows)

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

<details>
<summary><b>Run it on your own machine</b></summary>
<br>

The same pipeline runs from the command line. This example needs FFmpeg but no GPU, because `lanczos` is a plain resize:

```bash
cd VEnhancer-ComfyUI-Wrapper/serving
pip install -e .
videoserve input.mp4 output.mp4 --model lanczos --scale 2
```

The AI models also need a CUDA GPU and [some more setup](serving/README.md#run-on-your-own-machine).

</details>

## Models

| Model | Choose it for | Limit in the API | Licence |
| --- | --- | --- | --- |
| **FlashVSR+** (API default) | Most videos. One diffusion step, made for streaming | 4K | Apache-2.0 |
| **ReCaVSR** (new) | Speed. Works at exactly the size you ask for | 4K | Apache-2.0 |
| **Kandinsky VSR 2.0** (new) | Final renders where detail matters more than time | 4K | MIT |
| **RelayVSR** | Stable texture over long shots | 4K | Apache-2.0 |
| **SeedVR2 3B** and **7B** | Damaged or heavily compressed footage | 2560x1440 | Apache-2.0 |
| **Real-ESRGAN** | A smaller GPU. Works frame by frame, so fine texture can flicker | 4K | BSD-3-Clause |
| **VividFace** | Faces, after upscaling | 12 faces per segment | Apache-2.0 |
| **RIFE** | Frame rate | 240 fps | MIT |

"Choose it for" follows each model's design and its authors' descriptions, not a comparison made here. [Choosing a model](docs/models.md) has download sizes, default GPUs and more detail.

**Smaller GPU?** ReCaVSR, Kandinsky VSR 2.0 and SeedVR2 also come with 8-bit or 4-bit weights, and RelayVSR in ComfyUI always uses 8-bit ones. [Which to choose](docs/models.md#smaller-gpus)

### Kandinsky VSR 2.0

[Kandinsky VSR 2.0](https://github.com/kandinskylab/kandinsky-video-sr) by Kandinsky Lab, released in November 2026, is the **quality option**. It refines the video in overlapping tiles, with two diffusion steps per tile. To use it in the API, download its weights and name it in the job:

```bash
modal run modal_app.py::download --models kandinsky-vsr
```

```json
{
  "source": {"url": "https://example.com/input.mp4"},
  "upscale": {"model": "kandinsky-vsr", "scale": 2}
}
```

| | Kandinsky Lab's own figures |
| --- | --- |
| Time for 5 seconds of video, 2x | 38 s |
| Time for 5 seconds of video, 4x | 123 s |
| Peak GPU memory | 25.8 GiB |

These were measured by its authors on an H100, from 864x480, with a faster attention backend than this project installs. They have not been checked here, so expect different times. It is also in the ComfyUI picker, but needs [extra setup](docs/comfyui.md#kandinsky-vsr-20-and-recavsr) there. [More detail](docs/models.md#kandinsky-vsr-20)

## Results

There are no published sample clips or measurements yet. A first test on ten short clips is done, and a benchmark is being prepared from it. [Results](docs/results.md) says what will be published and how to measure it.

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
| The six upscalers, full weights (SeedVR2 as 7B) | Run on an L40S (48 GB) with ten short clips, up to 2560x1408 |
| Quality, compared by viewers | **Not published yet** |
| Smaller weights, face restoration, frame interpolation | Tested on CPU with stub networks or random weights. **Not run on a GPU yet** |
| 4K output, GPUs with less than 48 GB | **Not tested yet** |
| Deploying the API to Modal | **Not tested yet** |
| ComfyUI nodes | Tested inside ComfyUI on CPU, with tiny or placeholder weights |

## Documentation

| Page | For |
| --- | --- |
| [ComfyUI nodes](docs/comfyui.md) | Installing, every node and setting, where weights go |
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

The code of this repository is under the [MIT licence](LICENSE), except the FlashVSR+ code in `vsr/vendor/flashvsr_plus`, which is Apache-2.0 and has its own [licence file](vsr/vendor/flashvsr_plus/LICENSE).

The models keep their own licences, listed with credits in [serving/licenses](serving/licenses/README.md). They all allow commercial use. Check the licence of any model that you add yourself. No weights are stored in this repository.

## Credits

This project builds on the work of the authors of [FlashVSR+](https://github.com/OpenImagingLab/FlashVSR_Plus), [RelayVSR](https://github.com/kopperx/RelayVSR), [ReCaVSR](https://github.com/kopperx/ReCaVSR), [SeedVR2](https://huggingface.co/ByteDance-Seed/SeedVR2-3B), [Kandinsky VSR](https://github.com/kandinskylab/kandinsky-video-sr), [ComfyUI-SeedVR2](https://github.com/numz/ComfyUI-SeedVR2_VideoUpscaler), [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN), [VividFace](https://github.com/shulianz/VividFace), [Wan2.1](https://github.com/Wan-Video/Wan2.1) and [RIFE](https://github.com/hzwer/Practical-RIFE). If you publish research that uses a model, cite its authors.

It started as a wrapper for [VEnhancer](https://github.com/Vchitect/VEnhancer) by Jingwen He and others ([paper](https://arxiv.org/abs/2407.07667)), which gave it its name.
