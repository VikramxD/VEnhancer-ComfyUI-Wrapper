"""Modal deployment. Run ``modal deploy modal_app.py`` from this folder; see README.md.

    api (CPU) -> orchestrate (CPU, one container per job) -> GPU pools (one container per segment)

Everything specific to Modal is in this file. Settings are read from environment
variables when you deploy.

No ``from __future__ import annotations`` here: Modal reads the real types of class parameters.
"""

import os
import shutil
import time
from pathlib import Path

import modal

from videoserve import registry

NAME = os.environ.get("VIDEOSERVE_APP", "videoserve")
WEIGHTS, DATA = Path("/weights"), Path("/data")
MAX_GPUS = int(os.environ.get("VIDEOSERVE_MAX_GPUS", 8))  # per model; this caps your spending rate
KEEP_WARM = int(os.environ.get("VIDEOSERVE_KEEP_WARM", 0))  # idle GPU containers per model kept running
IDLE_SECONDS = int(os.environ.get("VIDEOSERVE_IDLE_SECONDS", 120))
RETENTION_HOURS = int(os.environ.get("VIDEOSERVE_RETENTION_HOURS", 72))  # job records themselves last 7 days
SNAPSHOT = os.environ.get("VIDEOSERVE_GPU_SNAPSHOT", "0") == "1"


def gpus(pool: str, default: str) -> list[str]:
    """GPU types in order of preference, e.g. VIDEOSERVE_GPU_FLASHVSR=H100,L40S."""
    return os.environ.get(f"VIDEOSERVE_GPU_{pool}", default).split(",")


# One type, not a list: Modal takes a single one where it is chosen per call.
SMALL_GPU = os.environ.get("VIDEOSERVE_GPU_SMALL", "A10")

app = modal.App(NAME)
weights = modal.Volume.from_name(f"{NAME}-weights", create_if_missing=True, version=2)
data = modal.Volume.from_name(f"{NAME}-data", create_if_missing=True, version=2)
records = modal.Dict.from_name(f"{NAME}-jobs", create_if_missing=True)
secret = modal.Secret.from_name(NAME, required_keys=["VIDEOSERVE_API_KEYS"])

# --- images ------------------------------------------------------------------

CORE = ["numpy>=1.26,<3", "pydantic>=2.7,<3", "httpx>=0.27,<1"]
CU128 = "https://download.pytorch.org/whl/cu128"


def base(python: str) -> modal.Image:
    return modal.Image.debian_slim(python_version=python).apt_install("ffmpeg", "git")


def checkout(image: modal.Image, repo: str, commit: str, path: str) -> modal.Image:
    """Fetch exactly one commit of an upstream repository."""
    return image.run_commands(
        f"git init -q {path} && cd {path} && git fetch -q --depth 1 {repo} {commit} && git checkout -q FETCH_HEAD"
    )


def settings() -> dict[str, str]:
    """The deploy-time settings. Containers import this file again and must see the same values."""
    names = [
        "APP", "MAX_GPUS", "KEEP_WARM", "IDLE_SECONDS", "RETENTION_HOURS", "GPU_SNAPSHOT", "MAX_JOBS",
        "KEEP_API_WARM", "MAX_SOURCE_BYTES", "MAX_UPLOAD_BYTES",
        "GPU_FLASHVSR", "GPU_RELAYVSR", "GPU_RECAVSR", "GPU_KANDINSKY", "GPU_SEEDVR2", "GPU_FRAMES", "GPU_FACES", "GPU_SMALL",
        "RECAVSR_COMPILE",
    ]
    return {key: os.environ[key] for name in names if (key := f"VIDEOSERVE_{name}") in os.environ}


def finish(image: modal.Image) -> modal.Image:
    return image.env({
        **settings(),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TORCHINDUCTOR_COMPILE_THREADS": "1",
    }).add_local_python_source("videoserve")


cpu_image = base("3.12").pip_install(*CORE, "fastapi>=0.115,<1", "huggingface_hub>=0.34").env(
    settings()
).add_local_python_source("videoserve")
flashvsr_image = finish(
    checkout(
        base("3.10").pip_install("torch==2.7.1", index_url=CU128).pip_install(
            *CORE, "einops==0.8.2", "imageio>=2.37", "imageio-ffmpeg>=0.6", "opencv-python-headless>=4.10",
            "Pillow>=10", "safetensors>=0.5", "tqdm>=4.66", "huggingface_hub>=0.28",
        ),
        registry.FLASHVSR_REPO, registry.FLASHVSR_COMMIT, "/opt/flashvsr_plus",
    ).run_commands("pip install --no-deps /opt/flashvsr_plus/operators/flashvsr_attn")
)
relayvsr_image = finish(
    checkout(
        base("3.12").pip_install("torch==2.10.0", index_url=CU128).pip_install(
            *CORE, "diffusers==0.37.1", "accelerate>=1.0,<2", "einops==0.8.2", "av>=17,<19", "safetensors>=0.6",
            "pillow>=10",
        ),
        registry.RELAYVSR_REPO, registry.RELAYVSR_COMMIT, "/opt/relayvsr",
    )
)
recavsr_image = finish(
    checkout(
        # Triton kernels need a C compiler at run time. The same goes for the next image.
        base("3.12").apt_install("build-essential").pip_install("torch==2.10.0", index_url=CU128).pip_install(
            *CORE, "triton>=3.6,<3.7", "diffusers==0.37.1", "einops==0.8.2", "av>=17,<19", "safetensors>=0.7",
            "opencv-python-headless>=4.13,<5",
            "comfy-kitchen==0.2.45",  # int8 kernels, for recavsr-int8
        ),
        registry.RECAVSR_REPO, registry.RECAVSR_COMMIT, "/opt/recavsr",
    )
)
kandinsky_image = finish(
    checkout(
        base("3.12").apt_install("build-essential").pip_install(
            "torch==2.11.0", "torchvision==0.26.0", index_url=CU128
        ).pip_install(
            *CORE, "diffusers==0.43.0", "accelerate>=1.0,<2", "transformers>=4.49,<6", "av>=18,<19", "einops==0.8.2",
            "gguf>=0.19,<1", "huggingface_hub>=1.0", "loguru>=0.7.3", "omegaconf==2.3.0", "pyyaml>=6",
            "safetensors>=0.8", "tqdm>=4.67",
        ),
        registry.KANDINSKY_REPO, registry.KANDINSKY_COMMIT, "/opt/kandinsky-sr",
    )
)
seedvr2_image = finish(
    checkout(
        base("3.12").pip_install("torch==2.10.0", "torchvision==0.25.0", index_url=CU128).pip_install(
            *CORE, "diffusers==0.37.1", "peft>=0.17,<1", "omegaconf==2.3.0", "rotary-embedding-torch>=0.5.3",
            "einops==0.8.2", "opencv-python-headless>=4.10", "safetensors>=0.6", "gguf", "matplotlib", "psutil", "tqdm",
        ),
        registry.SEEDVR2_REPO, registry.SEEDVR2_COMMIT, "/opt/seedvr2",
    )
)
frames_image = finish(
    base("3.12").pip_install("torch==2.10.0", "torchvision==0.25.0", index_url=CU128).pip_install(
        *CORE, "spandrel==0.4.2"
    )
)

faces_image = finish(
    base("3.12").pip_install("torch==2.10.0", index_url=CU128).pip_install(
        *CORE, "diffusers==0.37.1", "accelerate>=1.0,<2", "ftfy>=6", "transformers>=4.49,<6",
        "opencv-python-headless>=4.10,<5", "safetensors>=0.6",
    )
)

# --- GPU pools ------------------------------------------------------------------


def pool(**options):
    """Settings shared by all GPU pools. Each (class, model) pair scales on its own."""
    return app.cls(**{
        "volumes": {WEIGHTS: weights.read_only(), DATA: data},
        "cpu": 6.0, "memory": 32768, "timeout": 3600, "startup_timeout": 1200,
        "max_containers": MAX_GPUS, "min_containers": KEEP_WARM, "scaledown_window": IDLE_SECONDS,
        "retries": modal.Retries(max_retries=1, initial_delay=2.0),
        "enable_memory_snapshot": SNAPSHOT,
        "experimental_options": {"enable_gpu_snapshot": True} if SNAPSHOT else {},
        **options,
    })


class Worker:
    """Loads the model once per container, then takes one segment at a time."""

    model: str

    def _load(self) -> None:
        import logging

        from videoserve.engine import Engine

        logging.basicConfig(level=logging.INFO)
        self.engine = Engine(WEIGHTS)
        self.engine.load(self.model)

    def _run(self, job_id: str, task: dict) -> dict:
        if records.get(f"cancel:{job_id}"):
            raise RuntimeError("the job was cancelled")
        data.reload()
        result = self.engine.run(task)
        data.commit()
        return result


@pool(image=flashvsr_image, gpu=gpus("FLASHVSR", "L40S,A100-40GB"))
class FlashVSR(Worker):
    model: str = modal.parameter()

    @modal.enter(snap=SNAPSHOT)
    def load(self):
        self._load()

    @modal.method()
    def run(self, job_id: str, task: dict) -> dict:
        return self._run(job_id, task)


@pool(image=relayvsr_image, gpu=gpus("RELAYVSR", "L40S,A100-40GB"))
class RelayVSR(Worker):
    model: str = modal.parameter()

    @modal.enter(snap=SNAPSHOT)
    def load(self):
        self._load()

    @modal.method()
    def run(self, job_id: str, task: dict) -> dict:
        return self._run(job_id, task)


@pool(image=recavsr_image, gpu=gpus("RECAVSR", "L40S,A100-40GB"))
class ReCaVSR(Worker):
    model: str = modal.parameter()

    @modal.enter(snap=SNAPSHOT)
    def load(self):
        self._load()

    @modal.method()
    def run(self, job_id: str, task: dict) -> dict:
        return self._run(job_id, task)


# Tiles are joined in host memory as floats: 121 frames of 4K need about 40 GB.
@pool(image=kandinsky_image, gpu=gpus("KANDINSKY", "L40S,A100-40GB"), memory=65536)
class Kandinsky(Worker):
    model: str = modal.parameter()

    @modal.enter(snap=SNAPSHOT)
    def load(self):
        self._load()

    @modal.method()
    def run(self, job_id: str, task: dict) -> dict:
        return self._run(job_id, task)


@pool(image=seedvr2_image, gpu=gpus("SEEDVR2", "L40S,A100-80GB"), memory=65536)
class SeedVR2(Worker):
    model: str = modal.parameter()

    @modal.enter(snap=SNAPSHOT)
    def load(self):
        self._load()

    @modal.method()
    def run(self, job_id: str, task: dict) -> dict:
        return self._run(job_id, task)


@pool(image=frames_image, gpu=gpus("FRAMES", "A10,L4"), memory=16384)
class Frames(Worker):
    model: str = modal.parameter()

    @modal.enter(snap=SNAPSHOT)
    def load(self):
        self._load()

    @modal.method()
    def run(self, job_id: str, task: dict) -> dict:
        return self._run(job_id, task)


@pool(image=faces_image, gpu=gpus("FACES", "A10,L4"))
class Faces(Worker):
    model: str = modal.parameter()

    @modal.enter(snap=SNAPSHOT)
    def load(self):
        self._load()

    @modal.method()
    def run(self, job_id: str, task: dict) -> dict:
        return self._run(job_id, task)


@app.function(image=cpu_image, volumes={DATA: data}, cpu=4.0, memory=8192, timeout=3600, max_containers=MAX_GPUS)
def resize(job_id: str, task: dict) -> dict:
    from videoserve.engine import Engine

    data.reload()
    result = Engine(WEIGHTS).run(task)
    data.commit()
    return result


POOLS = {
    "flashvsr": FlashVSR, "relayvsr": RelayVSR, "recavsr": ReCaVSR, "kandinsky": Kandinsky, "seedvr2": SeedVR2,
    "frames": Frames, "faces": Faces,
}


def pool_for(model: str):
    """The pool that runs a model. Smaller weights get the cheaper GPU."""
    spec = registry.MODELS[model]
    cls = POOLS[spec.worker]
    return (cls.with_options(gpu=SMALL_GPU, max_containers=MAX_GPUS) if spec.small_gpu else cls)(model=model)


# --- jobs ------------------------------------------------------------------------


class DictStore:
    def get(self, key):
        return records.get(key)

    def put(self, key, value):
        records.put(key, value)

    def add(self, key, value):
        return records.put(key, value, skip_if_exists=True)


@app.function(image=cpu_image, volumes={DATA: data}, secrets=[secret], cpu=8.0, memory=16384, timeout=6 * 3600,
              max_containers=int(os.environ.get("VIDEOSERVE_MAX_JOBS", 20)))
def orchestrate(job_id: str) -> None:
    """Prepare, fan out, stitch and finish one job. Restarts pick up where they stopped."""
    import logging
    import tempfile

    from videoserve.service import execute_job

    logging.basicConfig(level=logging.INFO)

    def execute(pool_name: str, tasks: list[dict]):
        run = resize if pool_name == "cpu" else pool_for(tasks[0]["model"]).run
        return run.starmap([(job_id, task) for task in tasks], order_outputs=False)

    with tempfile.TemporaryDirectory(prefix="job-") as scratch:
        execute_job(
            job_id, DictStore(), shared=DATA / "jobs" / job_id, scratch=Path(scratch), uploads=DATA / "uploads",
            execute=execute, publish=data.commit, refresh=data.reload,
        )


class VolumeFiles:
    """Uploads and outputs through the Volume API: no mount, so many requests can share a container."""

    def save_upload(self, name: str, path: Path) -> None:
        with data.batch_upload() as batch:
            batch.put_file(path, f"/uploads/{name}")

    def has_upload(self, name: str) -> bool:
        return self._exists(f"/uploads/{name}")

    def read_output(self, job_id: str, name: str):
        path = f"/jobs/{job_id}/{name}"
        if not self._exists(path):
            raise FileNotFoundError(path)
        return data.read_file(path)

    @staticmethod
    def _exists(path: str) -> bool:
        try:
            return bool(data.listdir(path))
        except (modal.exception.NotFoundError, FileNotFoundError):
            return False


class ModalRunner:
    def start(self, job_id: str) -> str:
        return orchestrate.spawn(job_id).object_id

    def cancel(self, handle: str) -> None:
        modal.FunctionCall.from_id(handle).cancel()

    def lost(self, handle: str) -> bool:
        try:
            modal.FunctionCall.from_id(handle).get(timeout=0)
        except TimeoutError:  # the builtin: still queued or running
            return False
        except (modal.exception.ConnectionError, modal.exception.ServiceError):  # Modal could not say
            return False
        except Exception:  # including Modal's own FunctionTimeoutError and OutputExpiredError
            return True
        return True


@app.function(image=cpu_image, secrets=[secret], cpu=1.0, memory=1024, timeout=3600,
              min_containers=int(os.environ.get("VIDEOSERVE_KEEP_API_WARM", 0)))
@modal.concurrent(max_inputs=50)
@modal.asgi_app()
def api():
    from videoserve.api import create_app

    return create_app(DictStore(), VolumeFiles(), ModalRunner(), os.environ["VIDEOSERVE_API_KEYS"].split(","))


# --- upkeep ----------------------------------------------------------------------


# The faces image, because VividFace's prompt embedding is computed with torch after the download.
@app.function(image=faces_image, volumes={WEIGHTS: weights}, cpu=4.0, memory=16384, timeout=3 * 3600)
def download(models: str = "flashvsr-plus,rife") -> None:
    """Fetch weights into the Volume: ``modal run modal_app.py::download --models flashvsr-plus,rife``."""
    names = list(registry.MODELS) if models == "all" else [name.strip() for name in models.split(",")]
    unknown = set(names) - set(registry.MODELS)
    if unknown:
        raise ValueError(f"unknown models {sorted(unknown)}; choose from {sorted(registry.MODELS)}")
    for name in names:
        fetched = registry.download_weights(WEIGHTS, name)
        weights.commit()
        print(f"{name}: {', '.join(fetched) if fetched else 'already in place'}")


@app.function(image=cpu_image, volumes={DATA: data}, schedule=modal.Period(hours=6), timeout=1800)
def clean_up() -> None:
    """Delete uploads and job files past the retention time."""
    data.reload()
    limit = time.time() - RETENTION_HOURS * 3600
    for folder in (DATA / "uploads", DATA / "jobs"):
        for entry in folder.iterdir() if folder.is_dir() else ():
            newest = max((p.stat().st_mtime for p in [entry, *entry.glob("**/*")]), default=0)
            if newest < limit:
                shutil.rmtree(entry) if entry.is_dir() else entry.unlink()
    data.commit()
