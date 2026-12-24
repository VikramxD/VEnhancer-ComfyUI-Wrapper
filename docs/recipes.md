# Recipes

Each recipe is a complete API job in [recipes/](recipes). For ComfyUI, use the [example workflows](comfyui.md#start-with-a-workflow). The settings are starting points based on what each step does. They have not been tuned on real footage yet, so try a short clip first.

| Recipe | For | What it does |
| --- | --- | --- |
| [check-setup.json](recipes/check-setup.json) | A first test without a GPU | Plain 2x resize |
| [web-4k.json](recipes/web-4k.json) | 1080p or 1440p video for the web | FlashVSR+ to 2160p, light sharpening, web loudness, H.265 |
| [kandinsky-final.json](recipes/kandinsky-final.json) | A final render of a short clip | 2x with Kandinsky VSR 2.0, H.265 in high quality |
| [old-footage.json](recipes/old-footage.json) | Interlaced tape or DVD | Deinterlace, SeedVR2 3B to 1080p, a little grain |
| [ai-video.json](recipes/ai-video.json) | Clips from a video generator | 2x with FlashVSR+, double the frame rate, deband, grain |
| [talking-head.json](recipes/talking-head.json) | Interviews and webcam recordings | Light denoise, 2x, face restoration, web loudness |
| [edit-master.json](recipes/edit-master.json) | Continuing in an editing program | 2x with RelayVSR, high-quality ProRes, no finishing |
| [finish-only.json](recipes/finish-only.json) | Video that is already large enough | Deband, sharpen, grain, loudness, no AI model |

## Run a recipe

**Through the API.** Change `source.url` in the file to your video, then:

```bash
curl https://YOUR-WORKSPACE--videoserve-api.modal.run/v1/jobs \
  -H "Authorization: Bearer $VIDEOSERVE_KEY" \
  -H "Content-Type: application/json" \
  -d @docs/recipes/web-4k.json
```

To use a file from your computer, [upload it first](../serving/README.md#4-smoke-test) and replace `"url": "..."` with `"upload_id": "..."`. Download the weights of every model a recipe uses [before you run it](../serving/README.md#3-download-weights-and-deploy).

**On your own machine.** The `source` in the file is ignored:

```bash
videoserve input.mp4 output.mp4 --request docs/recipes/finish-only.json
```

## Adjust a recipe

- **Size:** give `scale` (1 to 4) or `height`, not both.
- **Skip upscaling:** set `upscale` to `null`. Leaving it out means 2x with the default model.
- **HDR source:** set `prepare.tonemap` to `true`. The output is SDR.
- **Your own look:** upload a 3D `.cube` file to `/v1/uploads` and put its id in `finish.lut_upload_id`. LUTs work through the API only.
- **Loudness:** `-14` LUFS is common for the web, and `-23` is the EBU R128 broadcast level.
- **Smaller files:** set `output.codec` to `h265` or `av1`. H.264 plays in the most places.

All fields are in the [API guide](../serving/README.md#api), and at `/docs` on your own API.
