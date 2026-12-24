# Results

**Nothing has been measured yet.** This page says what will be published and how to measure it, so that the first real numbers can be compared.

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
