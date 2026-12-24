# Contributing

Bug reports, measurements from real GPUs and new models are all welcome. For anything large, open an [issue](https://github.com/VikramxD/VEnhancer-ComfyUI-Wrapper/issues) first.

## Set up

You need Python 3.10 or newer, and FFmpeg with libx264.

```bash
git clone https://github.com/VikramxD/VEnhancer-ComfyUI-Wrapper
cd VEnhancer-ComfyUI-Wrapper/serving
pip install -e ".[api,modal,dev]" torch
pytest
ruff check .
```

That is the API. The tests of the ComfyUI nodes run inside a ComfyUI install, from the root of this repository and with ComfyUI's Python environment:

```bash
COMFYUI_PATH=/path/to/ComfyUI pytest tests
```

None of the tests need a GPU, a Modal account or real weights. Some API tests are skipped unless the [upstream checkouts](serving/README.md#tests) are present.

## Add a model

First check the licence of both the code and the weights. A model without a licence cannot be included. If a licence restricts use, such as non-commercial only, say so wherever users choose the model.

There are two ways to add an upscaler:

- **To the API and ComfyUI**, with the steps below. The nodes list every upscaler in the API's registry.
- **To ComfyUI only**, with one file in `vsr/models/` that defines `SPECS`. Do this when ComfyUI already runs the model. `vsr/models/relayvsr.py` is a short example. Then do steps 6 and 7.

1. **Adapter.** Add a file to `serving/videoserve/backends/` with a class that follows `Upscaler` in `base.py`. `load` imports the model code and moves the weights to the device. `process` takes frames and emits the same number, in order.
2. **Name.** Add the class to `_CLASSES` in `backends/__init__.py`, and its key to `UpscaleModel` in `schemas.py`.
3. **Registry.** Add a `ModelSpec` to `registry.py`: weights with their sizes, licence, source, limits, and warm-up and blend frames. Pin upstream code to a commit.
4. **Modal.** If the model needs its own packages, add an image and a pool to `modal_app.py`, and add the pool to `POOLS`.
5. **Tests.** Add tests that run without weights, with a small stand-in for the network.
6. **Licence.** Add the model to `serving/licenses/README.md`, with the text of its licence.
7. **Docs.** Add the model to the tables in `README.md`, `serving/README.md`, `docs/models.md` and `docs/comfyui.md`.

## Pull requests

- Keep each one to a single change, and say what you tested and on which hardware.
- Do not claim speed, memory or quality without a run to back it up. [How to measure](docs/results.md)
- Do not commit weights, keys or video that you may not share.
- Your contribution is published under the [MIT licence](LICENSE) of this repository.
