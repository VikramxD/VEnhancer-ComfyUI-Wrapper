# ComfyUI nodes

Six nodes under **video/upscaling**. They use ComfyUI's own video and image types, so they connect to any other node.

> [!NOTE]
> The nodes were tested inside ComfyUI on CPU, with tiny or placeholder weights. They have not run on a GPU or with the real weights yet.

## Install

You need ComfyUI 0.46 or newer. In your ComfyUI folder, with its Python environment active:

```bash
cd custom_nodes
git clone https://github.com/VikramxD/VEnhancer-ComfyUI-Wrapper
cd VEnhancer-ComfyUI-Wrapper
python -m pip install -r requirements.txt
```

Restart ComfyUI. The nodes use the torch that ComfyUI already has and do not pin it. To use **Restore Video Faces**, also install `requirements-faces.txt` in the same way.

**Coming from the old VEnhancer nodes?** They are gone, so old workflows show missing nodes. Replace them with **Load Video Upscaler** and **Upscale Video**. VEnhancer itself is not included, because its code has no licence.

## Start with a workflow

```mermaid
flowchart LR
    V[Load Video] --> U[Upscale Video]
    L[Load Video Upscaler] --> U
    U --> S[Save Video]
```

In ComfyUI, open **Templates** and look for this node pack, or load a file from [example_workflows](../example_workflows):

| Workflow | Use it for |
| --- | --- |
| **Upscale a video** | A video of any length, with its sound |
| **Upscale and finish a clip** | A short clip: upscale, match colours, sharpen, add grain, raise the frame rate. Face restoration is included but switched off |
| **Compare upscalers** | The same short clip through SeedVR2, RelayVSR and FlashVSR+ |

To try a workflow without downloading a model, choose **Resize only** in the picker.

## Nodes

### Load Video Upscaler

Picks the model. Connect its `upscaler` output to one of the two upscaling nodes. The model loads when it is first used.

| Model | Choose it for | Weights | Own settings |
| --- | --- | --- | --- |
| **SeedVR2** | Damaged or compressed footage | 3B, 7B or 7B sharp, each in int8, fp16 or [nvfp4](#smaller-gpus) | `color_correction`, `frames_per_chunk` |
| **RelayVSR** | Stable texture over long shots | 2x or 4x | `detail` |
| **FlashVSR+** | Most videos | `turbo`, or `base`, which is slower and finer | `motion`, `color_correction` |
| **Image upscaler** | A smaller GPU. One frame at a time | Real-ESRGAN, or any model in `models/upscale_models` | `deflicker` |
| **Resize only** | Comparing, and trying out a workflow | none | none |
| **Kandinsky VSR 2.0**, **ReCaVSR** | See [the model guide](models.md) | `default`, or smaller: `Q8` for Kandinsky, `int8` for ReCaVSR | none. [Extra setup](#kandinsky-vsr-20-and-recavsr) |

`download_missing` is on by default, and fetches weights that you do not have. When it is off, the node lists the links and where each file goes.

### Upscale Video

Takes a `video` and gives a `video`, with the sound kept. It works through the video one segment at a time and stores finished segments on disk, so use this node for anything long.

| Setting | Default | Meaning |
| --- | --- | --- |
| `size` | scale by 2 | `scale by` a factor from 0.25 to 8, or set the `short side` in pixels. 1080 gives Full HD and 2160 gives 4K for 16:9 video |
| `seed` | 0 | The same seed and settings aim for the same result |
| `segment_frames` | 121 | Frames held in memory at a time. Lower it if you run out of system memory. Segments overlap and are cross-faded |
| `crf` | 14 | H.264 quality of the result. Lower is better and larger |

### Upscale Video Frames

The same for `images` that you have already loaded, with the same `size` and `seed`. All frames stay in memory, so keep it to short clips.

### Change Video Frame Rate

Adds frames to reach `target_fps`, up to 240, with RIFE 4.26, RIFE 4.26 heavy, RIFE 4.25 or FILM. It does not blend across cuts. Connect `fps` from **Get Video Components**. `cut_threshold` sets how much the picture must change to count as a cut.

### Restore Video Faces (experimental)

Restores faces over many frames together with VividFace. `strength` is 0.8 by default, and 0 turns it off. It needs `requirements-faces.txt`. The model invents detail, so a face can differ from the real person.

### Finish Video Frames

- `match_color` brings the colours back to the original. Connect the frames from before upscaling to `source`.
- `sharpen` sharpens without bright halos.
- `grain` hides banding and the smooth look that upscalers can leave. Try 0.2.

## Optional kernels

Everything works without these. They only make two steps faster.

**Triton, for FlashVSR+ on Windows.** On Linux, PyTorch from PyPI installs Triton by itself. On Windows, FlashVSR+ falls back to plain PyTorch attention, which is slower. The community package [triton-windows](https://github.com/triton-lang/triton-windows) adds Triton. Its page lists which version belongs to your PyTorch, for example:

```bash
python -m pip install "triton-windows<3.10"   # for PyTorch 2.15
```

The portable ComfyUI also needs the steps for embedded Python on that page. We have not run this on Windows.

**Mojo, for Finish Video Frames without a GPU.** This node has a kernel written in [Mojo](https://mojolang.org) for when ComfyUI runs on the CPU. With a GPU, the node keeps using the GPU. It works on Linux, macOS with Apple silicon, and WSL:

```bash
python -m pip install -r requirements-kernels.txt
```

The kernel is compiled for your CPU the first time you use the node, which takes a few seconds and needs a C compiler such as gcc. Set `VSR_KERNELS=0` before starting ComfyUI to turn it off. The compiler takes about 300 MB. Its pip package is under Modular's own licence, which allows usage reports; this project turns them off when it runs the compiler.

[Timings, and how to measure your own machine](results.md#kernels)

## Where the weights go

| Model | Folder in `ComfyUI/models` | Download |
| --- | --- | --- |
| SeedVR2 | `diffusion_models`, `vae` | 2.5 GB (3B nvfp4) to 17.0 GB (7B fp16) |
| RelayVSR | `diffusion_models`, `vae` | 5.3 GB for each of 2x and 4x |
| FlashVSR+ | `diffusion_models/flashvsr_plus` | 7.0 GB for `turbo` |
| Real-ESRGAN | `upscale_models` | 67 MB |
| RIFE, FILM | `frame_interpolation` | 23 to 69 MB |
| VividFace | `videoserve/vividface` | 3.3 GB, plus 11 GB once |
| Kandinsky VSR 2.0, ReCaVSR | `videoserve/kandinsky-vsr`, `videoserve/recavsr` | 17.5 GB, 10.8 GB |
| Their smaller versions | `videoserve/kandinsky-vsr-q8`, `videoserve/recavsr-int8` | 12.3 GB, 6.5 GB |

Weights that are already in these folders are used as they are.

## Smaller GPUs

Choose smaller weights in `variant`. The sizes below are the main model file, so leave room for the frames as well. None of these have been measured here.

| Your GPU | Start with |
| --- | --- |
| RTX 50 series, 8 to 12 GB | SeedVR2 `3B nvfp4 (RTX 50)`, 2.0 GB |
| Other cards, 8 to 12 GB | SeedVR2 `3B int8`, 3.5 GB, which is the default, or **Image upscaler** |
| 16 GB | SeedVR2 `7B int8`, 8.3 GB, or `7B nvfp4 (RTX 50)`, 4.8 GB. RelayVSR is int8 already, 5.2 GB. ReCaVSR `int8`, 6.3 GB |
| 24 GB | Kandinsky VSR 2.0 `Q8`, or FlashVSR+, whose authors report 4K on an RTX 4090 |

- `nvfp4` stores weights in 4 bits, so it can lose a little detail. It also loads on older cards, but they have no fast kernels for it: use `int8` there.
- `int8` is fast on NVIDIA cards from the RTX 20 series on.
- If you run out of GPU memory, lower `frames_per_chunk` for SeedVR2 or ask for a smaller size.

[What the publishers of these files measured](models.md#smaller-gpus)

## Kandinsky VSR 2.0 and ReCaVSR

These two run through the code of the [API](../serving/README.md). They appear in the picker, but their own code and packages are not installed for you:

1. Clone the model's repository, [Kandinsky VSR](https://github.com/kandinskylab/kandinsky-video-sr) or [ReCaVSR](https://github.com/kopperx/ReCaVSR), at the commit named in [registry.py](../serving/videoserve/registry.py).
2. Install the packages that its image lists in [modal_app.py](../serving/modal_app.py). Use a separate ComfyUI environment, because they include specific versions of torch and other packages.
3. Before you start ComfyUI, set `VIDEOSERVE_KANDINSKY_DIR` or `VIDEOSERVE_RECAVSR_DIR` to the folder that you cloned.

They have only been listed in the picker so far, not run from it. The API sets all of this up for you, so it is the easier way to use them.
