# Architecture

The project has two parts:

- **The API** in [serving/](../serving). Its `videoserve` package processes the video and does not know about Modal or ComfyUI.
- **The ComfyUI nodes** in [vsr/](../vsr). SeedVR2 and RelayVSR run through ComfyUI's own implementation, and FlashVSR+ through a copy of its code. Face restoration, Kandinsky VSR 2.0 and ReCaVSR use the adapters of `videoserve`. A model that is added to its registry also appears in the nodes.

The rest of this page is about the API.

| Part | Role |
| --- | --- |
| `modal_app.py` | Images, GPU pools, storage and secrets. The only file that knows Modal |
| `videoserve/api.py` | HTTP routes. Validates and queues, and does no video work |
| `videoserve/service.py` | Takes a job from queued to finished, delivers the result, calls the webhook |
| `videoserve/pipeline.py` | The steps of one job, wherever the segments run |
| `videoserve/planner.py` | Output sizes and segment boundaries |
| `videoserve/engine.py` | Runs one segment through one model |
| `videoserve/backends/` | One adapter per model |
| `videoserve/media.py` | Everything that calls FFmpeg |
| `videoserve/registry.py` | Weights, pinned upstream commits, licences and limits |
| `videoserve/schemas.py` | The request and response format |

## A job, step by step

```mermaid
flowchart TB
    R[Request] --> API[API: validate and queue]
    API --> P[Prepare: decode once, clean up,<br>find shot cuts]
    P --> U[Upscale segments]
    U --> F[Restore faces in segments]
    F --> I[Interpolate segments]
    I --> X[Finish, add the audio, encode]
    X --> O[Output, optional upload and webhook]
```

1. **Prepare.** The source is decoded once into a high-quality intermediate file, with any clean-up applied. Shot cuts are found here.
2. **GPU steps.** Upscaling, face restoration and interpolation each split the video into segments, run them on their own GPU pool, and join them again. Steps that you did not ask for are skipped.
3. **Finish.** Finishing filters run at the output size, the audio comes back from the source, and the file is encoded on the CPU.

## Segments

Upscaling and face restoration aim for segments of 8 seconds, with at most 240 frames as the target. A boundary goes on a shot cut when there is one nearby, because nothing has to match across a cut.

When a boundary falls inside a shot, two things hide the seam:

- **Warm-up.** The model first sees some frames from before the boundary. Their output is thrown away.
- **Cross-fade.** Both segments render the first few frames after the boundary, and these are blended.

The number of frames for each is set per model in `registry.py`.

## Keeping the GPU busy

- Decoding and encoding run in threads beside the model, so that it does not wait for frames.
- RGB to YUV conversion runs on the GPU, and finished frames are copied back in the background.
- A model stays loaded between segments on the same container.
- After an out-of-memory error, the segment is tried once more in a low-memory mode.

How much this helps has not been measured yet.

## Failures and restarts

Each step writes its result under its final name only when it is complete. A job that is interrupted therefore continues from the last finished segment instead of paying for the same GPU time again.

Send an `Idempotency-Key` header with a job to make a retry safe: the same key with the same request returns the first job.

## Security

- Every route under `/v1` needs an API key, and each key sees only its own uploads and jobs.
- Source, output and webhook URLs must resolve to public addresses, so a job cannot reach internal services.
- Webhooks are signed. [How to check the signature](../serving/README.md#api)
- Upstream model code is pinned to a commit. Weights are checked against their expected size, and against a SHA-256 where one is recorded.
