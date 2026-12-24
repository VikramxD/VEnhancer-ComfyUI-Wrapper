# Training a small upscaler for AI-generated video

An experiment, not a released model. **It has not run on a GPU yet, and it costs money to run.** It is on hold until the [benchmark](https://github.com/VikramxD/pixelupbench) shows which kind of clip existing models handle worst.

It fine-tunes [T-NERVE](https://huggingface.co/Phips/T-NERVE) (2x, 1.84M parameters, Apache-2.0) twice, from the same starting point and on the same crops. The only difference is the damage in the training clips:

| Copy | Damage |
| --- | --- |
| `codec` | Half size, then H.264 |
| `generated` | Half size, then the encoder and decoder of the Wan 2.1 video generator, then the same H.264 |

If `generated` wins, the gain comes from the new kind of data and not from extra training.

## Run it on Modal

You need a Modal account and `pip install modal && modal setup`. Run these from this folder:

```bash
modal run --detach modal_app.py --trial   # a few clips and 200 steps, to find errors cheaply
modal run --detach modal_app.py           # the real run
```

The real run should take about 5 hours on an A10, roughly $7. The time limits on the GPU functions keep the real run and the blind comparison under $15 at the prices of 23 December 2026. The trial is extra, and running the command again starts a new set of limits. Training saves its state every 2,000 steps, so an interrupted run continues from there.

Then put 20 AI-generated clips in a folder, up to 6 seconds each and at most 720p:

```bash
modal run modal_app.py::compare --clips my_clips   # writes 01_A.mp4, 01_B.mp4 and so on to blind/
modal run modal_app.py::answer --choices ABBA...   # one letter for each clip, in order
```

## When to continue

These limits were set before any result. Continue only if all three hold:

1. On unseen `generated` clips, the `generated` copy's DISTS is at least 10% lower than the `codec` copy's.
2. Its flicker on those clips is no higher. Flicker here is how far the frame-to-frame changes are from those of the sharp clip.
3. You prefer it to the original T-NERVE in at least 15 of 20 blind comparisons.

DISTS decides because training uses LPIPS, as the original T-NERVE did. LPIPS is still reported.

## Before publishing any weights

- **Rights to the footage.** The clips come from [BODY-video-sr-natural](https://huggingface.co/datasets/Phips/BODY-video-sr-natural), which is labelled Apache-2.0. It descends from FlashVSR's data, whose authors collected clips from Pexels, Videvo and Pixabay. Pexels' terms prohibit unauthorised bulk copying and data collection for machine learning. Keep these weights private, and retrain on footage with clear rights for a release.
- **Overlap with the benchmark.** The clips have numbered names, so check their frames against the benchmark's sources before trusting its scores for this model.
- **Overlap with T-NERVE.** Its author trained on the same collection, so it may have seen some of our test clips. Both copies share that advantage, so comparing them stays fair.

## Test without a GPU

```bash
pip install torch diffusers safetensors huggingface_hub numpy pillow pytest   # and ffmpeg
python -m pytest
```
