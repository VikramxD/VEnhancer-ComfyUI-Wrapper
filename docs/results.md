# Results

**No model results are published here yet.** A first test on ten short clips is done, and a benchmark is being prepared from it. This page says what will be published and how to measure it, so that your own numbers can be compared. The only timings here so far are for the [CPU kernel](#kernels).

## What will go here

1. **Sample clips:** the source next to every upscaler, from the same clip.
2. **Speed and memory**, one row per run:

   | Model | GPU | Input | Output | Frames | Seconds | Output frames per second | Peak GPU memory | Commit |
   | --- | --- | --- | --- | --- | --- | --- | --- | --- |
   | | | | | | | | | |

3. **Known weak points:** clips where a model does badly.

## How to measure

- Use clips that you may publish. Cover a face, fine texture, fast motion, a shot cut and text.
- Use the same clip, output size and seed (`42`) for every model, with no finishing, so that only the model differs.
- Include `lanczos` as the baseline.
- Run each job twice. The first run includes the container start and loading the weights. Report the second.
- Take the times from the worker log, which prints a line for each segment, such as `flashvsr-plus segment 0: 240 frames in ...s`. The frame count includes warm-up frames.
- Take peak memory from the GPU metrics of the container in the Modal dashboard.
- Note the commit, the GPU type and any setting that you changed.

Share your numbers in an [issue](https://github.com/VikramxD/VEnhancer-ComfyUI-Wrapper/issues), also when they are bad.

## Kernels

**Finish Video Frames** with colour matching, sharpening and grain, in milliseconds per frame. Measured on a 4-core Intel Xeon at 2.1 GHz with PyTorch 2.16, without a GPU:

| Output | Before | PyTorch now | Mojo kernel |
| --- | --- | --- | --- |
| 1920x1080 | 372 | 120 | 31 |
| 3840x2160 | 1206 | 523 | 104 |

These are the fastest of three runs on random frames. "Before" is the version without the kernel and the faster PyTorch sharpening. In the last column, about 40 ms of each 4K frame is PyTorch making the random numbers for the grain, so that a seed gives the same grain with and without the kernel.

To measure your own machine, with its GPU if it has one:

```bash
COMFYUI_PATH=/path/to/ComfyUI python scripts/benchmark_kernels.py
```

It needs no weights. On an NVIDIA GPU it also times the attention of FlashVSR+ with and without Triton.
