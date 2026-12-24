"""The HTTP API. It only validates, records and hands over; no video work happens here."""

from __future__ import annotations

import hashlib
import hmac
import os
import tempfile
import time
import uuid
from pathlib import Path
from typing import Iterable, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from . import __version__
from .registry import MODELS
from .schemas import Job, JobRequest, Upload
from .service import CONTENT_TYPES, FINAL, Files, Runner, Store, new_record, public, update, upload_name

MAX_UPLOAD_BYTES = int(os.environ.get("VIDEOSERVE_MAX_UPLOAD_BYTES", 4 * 2**30 - 2**20))
STALE_SECONDS = 120


def create_app(store: Store, files: Files, runner: Runner, api_keys: Iterable[str]) -> FastAPI:
    keys = [key.strip() for key in api_keys if key.strip()]
    if not keys or min(map(len, keys)) < 24:
        raise RuntimeError("set at least one API key of 24 characters or more")
    app = FastAPI(title="videoserve", version=__version__,
                  description="Open-source video upscaling and post-production.")
    bearer = HTTPBearer(auto_error=False)

    def owner(credentials: Optional[HTTPAuthorizationCredentials] = Depends(bearer)) -> str:
        """Identify the caller. Each key sees only its own uploads and jobs."""
        given = credentials.credentials.encode() if credentials else b""
        # Compare with every key, so that timing does not tell which one was close.
        if not sum([hmac.compare_digest(given, key.encode()) for key in keys]):
            raise HTTPException(401, "missing or wrong API key", {"WWW-Authenticate": "Bearer"})
        return hashlib.sha256(given).hexdigest()[:16]

    def load(job_id: str, caller: str) -> dict:
        record = store.get(f"job:{job_id}")
        if record is None or record["owner"] != caller:
            raise HTTPException(404, "no such job")
        if record["state"] not in FINAL and store.get(f"cancel:{job_id}"):
            # A progress report may have landed just after the cancellation.
            return {**record, "state": "cancelled", "stage": "cancelled"}
        if record["state"] not in FINAL and time.time() - record["updated_at"] > STALE_SECONDS:
            handle = store.get(f"handle:{job_id}")
            if handle and runner.lost(handle):
                latest = store.get(f"job:{job_id}")
                record = latest if latest["state"] in FINAL else update(
                    store, job_id, state="failed", stage="failed", error="the job stopped unexpectedly; submit it again"
                )
        return record

    @app.get("/healthz", include_in_schema=False)
    def healthz() -> dict:
        return {"ok": True, "version": __version__}

    @app.get("/v1/models")
    def models(_: str = Depends(owner)) -> list[dict]:
        return [
            {
                "id": m.key, "kind": m.kind, "title": m.title, "good_for": m.good_for, "licence": m.licence,
                "source": m.source, "variant_of": m.variant_of or None,
                "max_scale": m.max_scale if m.kind == "upscale" else None,
                "max_output_pixels": m.max_output_pixels if m.kind == "upscale" else None,
            }
            for m in MODELS.values()
        ]

    @app.post("/v1/uploads", status_code=201)
    async def upload(request: Request, caller: str = Depends(owner)) -> Upload:
        """Send the raw bytes of a video or a .cube LUT as the request body."""
        size, upload_id = 0, uuid.uuid4().hex
        with tempfile.NamedTemporaryFile(prefix="upload-") as handle:
            async for chunk in request.stream():
                size += len(chunk)
                if size > MAX_UPLOAD_BYTES:
                    raise HTTPException(413, f"uploads are limited to {MAX_UPLOAD_BYTES} bytes; use source.url instead")
                await run_in_threadpool(handle.write, chunk)
            if not size:
                raise HTTPException(400, "the request body is empty")
            handle.flush()
            await run_in_threadpool(files.save_upload, upload_name(caller, upload_id), Path(handle.name))
        return Upload(upload_id=upload_id, bytes=size)

    @app.post("/v1/jobs", status_code=202)
    def submit(
        body: JobRequest, caller: str = Depends(owner),
        idempotency_key: Optional[str] = Header(None, max_length=200),
    ) -> Job:
        """Queue a job. Repeat a request with the same Idempotency-Key and it is not run twice."""
        for upload_id in filter(None, (body.source.upload_id, body.finish.lut_upload_id)):
            if not files.has_upload(upload_name(caller, upload_id)):
                raise HTTPException(422, f"no upload {upload_id}")
        job_id = uuid.uuid4().hex
        if idempotency_key:
            slot = f"idempotency:{caller}:{hashlib.sha256(idempotency_key.encode()).hexdigest()}"
            if not store.add(slot, job_id):
                record = store.get(f"job:{store.get(slot)}")
                if record is None:
                    raise HTTPException(409, "a request with this Idempotency-Key is being accepted; try again shortly")
                if record["request"] != body.model_dump(mode="json"):
                    raise HTTPException(422, "this Idempotency-Key was used for a different request")
                return public(record)
        record = new_record(job_id, caller, body)
        store.put(f"job:{job_id}", record)
        try:
            handle = runner.start(job_id)
        except Exception:
            update(store, job_id, state="failed", stage="failed", error="the job could not be queued; submit it again")
            raise
        store.put(f"handle:{job_id}", handle)
        return public(record)

    @app.get("/v1/jobs/{job_id}")
    def status(job_id: str, caller: str = Depends(owner)) -> Job:
        return public(load(job_id, caller))

    @app.delete("/v1/jobs/{job_id}")
    def cancel(job_id: str, caller: str = Depends(owner)) -> Job:
        record = load(job_id, caller)
        if record["state"] in FINAL:
            return public(record)
        store.put(f"cancel:{job_id}", True)
        if handle := store.get(f"handle:{job_id}"):
            runner.cancel(handle)
        return public(update(store, job_id, state="cancelled", stage="cancelled"))

    @app.get("/v1/jobs/{job_id}/output")
    def output(job_id: str, caller: str = Depends(owner)) -> StreamingResponse:
        record = load(job_id, caller)
        if record["state"] != "succeeded":
            raise HTTPException(409, f"the job is {record['state']}")
        result = record["result"]
        try:
            chunks = files.read_output(job_id, result["file"])
        except FileNotFoundError:
            raise HTTPException(410, "the output has expired") from None
        name = Path(result["file"])
        return StreamingResponse(
            chunks, media_type=CONTENT_TYPES[name.suffix],
            headers={
                "Content-Length": str(result["bytes"]),
                "Content-Disposition": f'attachment; filename="{job_id}{name.suffix}"',
            },
        )

    return app
