# videoserve

An HTTP API for open-source video upscaling and post-production, built to run on [Modal](https://modal.com). One request can clean up, upscale, restore faces, interpolate, grade and encode a video.

> **Status:** the pipeline and the API are tested on CPU. The six upscalers have run with their full weights on an L40S (48 GB) on Modal, called directly and not through this app. The smaller weights, face restoration and interpolation have not run on a GPU, and the app has not been deployed yet. Start with the [smoke test](#4-smoke-test) before relying on it.

## How it works

```
client -> api (CPU) -> orchestrate (CPU, one per job) -> GPU pools (one container per segment)
                            prepare                        upscale, faces, interpolate
                            stitch, finish, encode
```

- A video is cut into segments, at shot cuts where possible. Segments run in parallel on separate GPUs, so a long video finishes sooner without needing a bigger GPU.
- A segment that starts in the middle of a shot gets extra frames for the model to warm up on, and is cross-faded into the one before it.
- Each model has its own image and its own pool, and scales to zero when idle. Models stay loaded between segments.
- Decoding and encoding run in threads beside the GPU, and colour conversion runs on the GPU, so the model does not wait for frames.
- Finished segments are kept. A job that restarts continues where it stopped.

Everything specific to Modal is in `modal_app.py`. The `videoserve` package does not import it, so other front ends, such as ComfyUI nodes, can use `videoserve/backends` directly.

## Models

| `upscale.model` | Good for | Default GPU | Licence |
| --- | --- | --- | --- |
| `flashvsr-plus` (default) | One-step streaming diffusion, up to 4K | L40S, A100 40 GB | Apache-2.0 |
| `relayvsr` | Stable texture over long shots. Always computes 4x, then resizes | L40S, A100 40 GB | Apache-2.0 |
| `recavsr` | Fast one-step streaming at exactly the size you ask for, up to 4K | L40S, A100 40 GB | Apache-2.0 |
| `kandinsky-vsr` | Detailed two-step diffusion for final renders, up to 4K. Slow. Trained on 24 fps footage | L40S, A100 40 GB | MIT |
| `seedvr2-3b` | Damaged or heavily compressed footage, up to 2560x1440 pixels | L40S, A100 80 GB | Apache-2.0 |
| `seedvr2-7b` | The larger SeedVR2, slowest and most expensive | L40S, A100 80 GB | Apache-2.0 |
| `recavsr-int8`, `kandinsky-vsr-q8`, `seedvr2-3b-q8`, `seedvr2-7b-q4` | The models above with [smaller weights](../docs/models.md#smaller-gpus) | A10 | as above |
| `realesrgan` | Per-frame GAN on a small GPU. Fine texture can flicker | A10, L4 | BSD-3-Clause |
| `lanczos` | Plain resize without AI, for comparisons and tests | none | none needed |

Frame interpolation uses RIFE 4.25 (MIT). Face restoration uses VividFace (Apache-2.0) with the YuNet detector (MIT), on an A10 or L4. Upstream code is fetched at pinned commits when the images are built. The licence texts and credits are in [licenses/](licenses/README.md). All of them allow commercial use. VEnhancer is not included, because its repository has no licence file.

## Deploy to Modal

You need a [Modal account](https://modal.com). Building images, downloading weights, storing files and running jobs are all billed to it.

### 1. Install and sign in

```bash
cd serving
pip install -e ".[modal]"
modal setup
```

### 2. Create the API key

```bash
export VIDEOSERVE_KEY=$(openssl rand -hex 24)
modal secret create videoserve \
  VIDEOSERVE_API_KEYS=$VIDEOSERVE_KEY \
  VIDEOSERVE_WEBHOOK_SECRET=$(openssl rand -hex 24)
```

`VIDEOSERVE_API_KEYS` takes several keys separated by commas. Each key sees only its own uploads and jobs. Keep a copy of both values.

### 3. Download weights and deploy

```bash
modal run modal_app.py::download --models flashvsr-plus,rife,realesrgan,vividface
modal deploy modal_app.py
```

Use `--models all` for every model. For `vividface` this also downloads Wan's 11 GB text encoder once, keeps one small vector from it and discards the rest. The deploy command prints the address of the API. Interactive documentation is at `/docs` on that address.

### 4. Smoke test

First without a GPU, then with the default model on a short clip:

```bash
export API=https://YOUR-WORKSPACE--videoserve-api.modal.run
AUTH="Authorization: Bearer $VIDEOSERVE_KEY"

ID=$(curl -s -H "$AUTH" --data-binary @clip.mp4 $API/v1/uploads | jq -r .upload_id)

curl -s -H "$AUTH" -H "Content-Type: application/json" $API/v1/jobs \
  -d "{\"source\": {\"upload_id\": \"$ID\"}, \"upscale\": {\"model\": \"lanczos\"}}"

curl -s -H "$AUTH" -H "Content-Type: application/json" $API/v1/jobs \
  -d "{\"source\": {\"upload_id\": \"$ID\"}}"

curl -s -H "$AUTH" $API/v1/jobs/JOB_ID
curl -s -L -H "$AUTH" -o upscaled.mp4 $API/v1/jobs/JOB_ID/output
```

The first job on a model is slower, because it starts a container and loads the weights.

## API

| Route | Purpose |
| --- | --- |
| `GET /v1/models` | Models, limits and licences |
| `POST /v1/uploads` | Raw bytes of a video or a `.cube` LUT, returns `upload_id` |
| `POST /v1/jobs` | Queue a job. Send an `Idempotency-Key` header to make retries safe |
| `GET /v1/jobs/{id}` | State, stage, progress, error, result |
| `DELETE /v1/jobs/{id}` | Cancel |
| `GET /v1/jobs/{id}/output` | Download the result |

Modal ends a request that takes longer than 150 seconds to answer, and an upload counts towards that. For large files use `source.url`, and `output.put_url` for the result.

A job with every stage in use. All of them except `source` are optional:

```json
{
  "source": {"url": "https://example.com/input.mp4"},
  "prepare": {"deinterlace": false, "denoise": "light", "stabilize": false, "tonemap": false},
  "upscale": {"model": "flashvsr-plus", "height": 2160, "motion": "normal", "seed": 42},
  "faces": {"strength": 0.7},
  "interpolate": {"fps": 60},
  "finish": {"deband": true, "sharpen": 0.2, "lut_upload_id": null, "grain": 4, "loudness_lufs": -14},
  "output": {"codec": "h265", "quality": "high", "bit_depth": 10, "put_url": "https://bucket.example.com/presigned"},
  "webhook_url": "https://example.com/hooks/video"
}
```

`faces` is off unless you ask for it. It finds faces, follows each one through the shot and restores it over many frames at once, so detail does not flicker. Faces whose crop is under 64 pixels, and all but the 12 largest per segment, are left alone. The model invents plausible detail, so a restored face can differ from the real person. Tell your users this, and do not use it on footage meant to identify someone.

Leave out `upscale` for 2x with the default model, or set it to `null` to skip upscaling. Codecs are `h264`, `h265`, `av1` and `prores`.

The webhook receives the finished job as JSON. To check it, compute HMAC-SHA256 with your webhook secret over `X-Videoserve-Timestamp`, a dot and the raw body, and compare it with `X-Videoserve-Signature` (`sha256=...`).

## Settings

Set these in the shell when you run `modal deploy`:

| Variable | Default | Meaning |
| --- | --- | --- |
| `VIDEOSERVE_MAX_GPUS` | 8 | Most GPU containers **per model**. This caps how fast you can spend |
| `VIDEOSERVE_KEEP_WARM` | 0 | GPU containers per model kept running while idle. You pay for them all the time |
| `VIDEOSERVE_IDLE_SECONDS` | 120 | How long a GPU container waits for more work |
| `VIDEOSERVE_MAX_JOBS` | 20 | Jobs that run at once. The rest wait in the queue |
| `VIDEOSERVE_KEEP_API_WARM` | 0 | Set to 1 to avoid a cold start of the API itself |
| `VIDEOSERVE_GPU_FLASHVSR`, `_RELAYVSR`, `_RECAVSR`, `_KANDINSKY`, `_SEEDVR2`, `_FRAMES`, `_FACES` | see above | GPU types in order of preference, such as `H100,L40S` |
| `VIDEOSERVE_GPU_SMALL` | `A10` | GPU type for the models with smaller weights. One type, not a list |
| `VIDEOSERVE_RECAVSR_COMPILE` | 0 | 1 compiles ReCaVSR. The first run in each container gets slower and later ones faster, so it suits long jobs |
| `VIDEOSERVE_GPU_SNAPSHOT` | 0 | 1 turns on Modal's GPU memory snapshots (alpha) for faster cold starts. Untested here |
| `VIDEOSERVE_RETENTION_HOURS` | 72 | When uploads and outputs are deleted |
| `VIDEOSERVE_MAX_SOURCE_BYTES` | 8 GiB | Largest file fetched from `source.url` |
| `VIDEOSERVE_MAX_UPLOAD_BYTES` | just under 4 GiB | Largest direct upload |
| `VIDEOSERVE_APP` | `videoserve` | Name of the app, its secret and its volumes. Use another name for a staging copy |

### Cost

In December 2026 Modal's [price list](https://modal.com/pricing) had the L40S at $0.000553 per second, about $2 per hour, and the A10 at $0.000275. CPU, memory and storage come on top. With the default of 8 GPUs, one busy L40S model costs about $16 per hour at most. For a first test, deploy with `VIDEOSERVE_MAX_GPUS=1`, and set a budget for your Modal workspace.

There are no speeds in this document yet. [Results](../docs/results.md) says what will be published.

## Run on your own machine

This needs ffmpeg with libx264.

```bash
pip install -e .
videoserve input.mp4 output.mp4 --model lanczos --scale 2
```

For an AI model you also need its packages, listed per image in `modal_app.py`, and a CUDA GPU. FlashVSR+, RelayVSR, ReCaVSR, Kandinsky VSR and SeedVR2 need the upstream checkout as well, in `VIDEOSERVE_FLASHVSR_DIR`, `VIDEOSERVE_RELAYVSR_DIR`, `VIDEOSERVE_RECAVSR_DIR`, `VIDEOSERVE_KANDINSKY_DIR` or `VIDEOSERVE_SEEDVR2_DIR`. ReCaVSR runs on Python 3.11 to 3.13, and Kandinsky VSR on 3.12 or newer. Add `--download` to fetch the weights.

## Limits

- Output is SDR. HDR input is refused unless you set `prepare.tonemap`.
- Sources can be up to 30 minutes and 200,000 frames.
- Encoding uses the CPU. Modal does not promise access to the GPU's video encoder.

## Tests

```bash
pip install -e ".[api,modal,dev]" torch
pytest
```

Tests of the upstream adapters are skipped unless the `VIDEOSERVE_*_DIR` variables above point at the pinned checkouts and their packages are installed. The test of `kandinsky-vsr-q8` also needs `cyclopts`, and the one of `recavsr-int8` needs `comfy-kitchen`. For the face restoration comparisons, `VIDEOSERVE_DIFFSYNTH_DIR` is the `diffsynth` folder of the unpacked diffsynth 1.1.7 wheel and `VIDEOSERVE_YUNET` is the detector file.
