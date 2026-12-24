"""Job records and the function that carries a job from queued to finished.

The platform supplies three things: a ``Store`` for records, a ``Files`` for
uploads and outputs, and a way to start and cancel ``execute_job``.
"""

from __future__ import annotations

import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Iterator, Optional, Protocol

from . import media, net
from .pipeline import Host, run_job
from .planner import PlanError
from .schemas import Job, JobRequest

log = logging.getLogger(__name__)

FINAL = {"succeeded", "failed", "cancelled"}
MAX_SOURCE_BYTES = int(os.environ.get("VIDEOSERVE_MAX_SOURCE_BYTES", 8 * 2**30))
CONTENT_TYPES = {".mp4": "video/mp4", ".mov": "video/quicktime"}


class Store(Protocol):
    def get(self, key: str) -> Any: ...
    def put(self, key: str, value: Any) -> None: ...
    def add(self, key: str, value: Any) -> bool:
        """Store only if the key is new; tells whether it was."""


class Files(Protocol):
    def save_upload(self, name: str, path: Path) -> None: ...
    def has_upload(self, name: str) -> bool: ...
    def read_output(self, job_id: str, name: str) -> Iterator[bytes]: ...


class Runner(Protocol):
    def start(self, job_id: str) -> str:
        """Begin executing the job and return a handle."""

    def cancel(self, handle: str) -> None: ...
    def lost(self, handle: str) -> bool:
        """True when the execution ended without finishing its record."""


class Cancelled(Exception):
    pass


def new_record(job_id: str, owner: str, request: JobRequest) -> dict:
    now = time.time()
    job = Job(id=job_id, created_at=now, updated_at=now)
    return {**job.model_dump(), "owner": owner, "request": request.model_dump(mode="json")}


def public(record: dict) -> Job:
    return Job.model_validate({k: record[k] for k in Job.model_fields})


def upload_name(owner: str, upload_id: str) -> str:
    return f"{owner}-{upload_id}"


def update(store: Store, job_id: str, **changes) -> dict:
    record = {**store.get(f"job:{job_id}"), **changes, "updated_at": time.time()}
    store.put(f"job:{job_id}", record)
    return record


def execute_job(
    job_id: str, store: Store, *, shared: Path, scratch: Path, uploads: Path,
    execute: Callable, publish: Callable[[], None] = lambda: None, refresh: Callable[[], None] = lambda: None,
    limits=None,
) -> None:
    """Run one job. Never raises for a failed job: the record carries the outcome."""
    record = store.get(f"job:{job_id}")
    if record is None or record["state"] in FINAL:
        return
    request = JobRequest.model_validate(record["request"])

    def report(stage: str, progress: float) -> None:
        if store.get(f"cancel:{job_id}"):
            raise Cancelled
        update(store, job_id, state="running", stage=stage, progress=round(progress, 3))

    try:
        report("fetching", 0.0)
        refresh()
        shared.mkdir(parents=True, exist_ok=True)
        source = _source(request, record["owner"], scratch, uploads)
        lut = _lut(request, record["owner"], uploads)
        host = Host(shared, scratch, execute, report, publish, refresh, **({"limits": limits} if limits else {}))
        result = run_job(request, source, host, lut=lut)
        if request.output.put_url:
            report("delivering", 0.97)
            path = shared / result["file"]
            net.upload(path, request.output.put_url, CONTENT_TYPES[path.suffix])
        outcome = dict(state="succeeded", stage="done", progress=1.0, result=result)
    except Cancelled:
        outcome = dict(state="cancelled", stage="cancelled")
    except (PlanError, media.MediaError, net.FetchError) as error:
        outcome = dict(state="failed", stage="failed", error=str(error))
    except Exception:
        log.exception("job %s failed", job_id)
        outcome = dict(state="failed", stage="failed", error="internal error; the server log has the details")
    record = update(store, job_id, **outcome)
    if request.webhook_url:
        net.notify(request.webhook_url, public(record).model_dump(), os.environ.get("VIDEOSERVE_WEBHOOK_SECRET", ""))


def _source(request: JobRequest, owner: str, scratch: Path, uploads: Path) -> Path:
    if request.source.upload_id:
        path = uploads / upload_name(owner, request.source.upload_id)
        if not path.is_file():
            raise PlanError("the uploaded source has expired; upload it again")
        return path
    target = scratch / "source"
    net.download(request.source.url, target, max_bytes=MAX_SOURCE_BYTES)
    return target


def _lut(request: JobRequest, owner: str, uploads: Path) -> Optional[Path]:
    if not request.finish.lut_upload_id:
        return None
    path = uploads / upload_name(owner, request.finish.lut_upload_id)
    if not path.is_file():
        raise PlanError("the uploaded LUT has expired; upload it again")
    with open(path, "rb") as handle:
        head = handle.read(4096)
    if path.stat().st_size > 32 * 2**20 or b"\0" in head or b"LUT_3D_SIZE" not in head:
        raise PlanError("the LUT is not a 3D .cube file")
    return path
