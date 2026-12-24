"""The HTTP API end to end, with in-memory storage in place of Modal."""

import threading
import time
from typing import get_args

import pytest
from fastapi.testclient import TestClient

from videoserve import net, service
from videoserve.api import create_app
from videoserve.engine import Engine
from videoserve.schemas import JobRequest, UpscaleModel

ALICE, BOB = "alice-key-0123456789abcdef", "bob-key-0123456789abcdefgh"
URL_JOB = {"source": {"url": "https://example.com/a.mp4"}, "upscale": {"model": "lanczos", "scale": 2}}


class MemoryStore(dict):
    def put(self, key, value):
        self[key] = value

    def add(self, key, value):
        return self.setdefault(key, value) is value


class DiskFiles:
    def __init__(self, root):
        self.root = root
        (root / "uploads").mkdir()

    def save_upload(self, name, path):
        (self.root / "uploads" / name).write_bytes(path.read_bytes())

    def has_upload(self, name):
        return (self.root / "uploads" / name).is_file()

    def read_output(self, job_id, name):
        return iter([(self.root / "jobs" / job_id / name).read_bytes()])


class ThreadRunner:
    def __init__(self, store, root):
        self.store, self.root, self.started, self.cancelled = store, root, [], []
        self.run, self.dead = True, False

    def start(self, job_id):
        self.started.append(job_id)
        if self.run:
            threading.Thread(target=self.work, args=(job_id,), daemon=True).start()
        return f"handle-{job_id}"

    def work(self, job_id):
        scratch = self.root / f"scratch-{job_id}"
        scratch.mkdir()
        engine = Engine(self.root)
        service.execute_job(
            job_id, self.store, shared=self.root / "jobs" / job_id, scratch=scratch, uploads=self.root / "uploads",
            execute=lambda pool, tasks: map(engine.run, tasks),
        )

    def cancel(self, handle):
        self.cancelled.append(handle)

    def lost(self, handle):
        return self.dead


@pytest.fixture
def world(tmp_path):
    store = MemoryStore()
    runner = ThreadRunner(store, tmp_path)
    app = create_app(store, DiskFiles(tmp_path), runner, [ALICE, BOB])

    def client(key):
        return TestClient(app, headers={"Authorization": f"Bearer {key}"} if key else {})

    return client, runner, store


def wait(client, job_id):
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        job = client.get(f"/v1/jobs/{job_id}").json()
        if job["state"] in service.FINAL:
            return job
        time.sleep(0.1)
    pytest.fail("the job did not finish")


def test_upload_run_and_download(world, clip):
    client, *_ = world
    alice, bob = client(ALICE), client(BOB)
    sent = alice.post("/v1/uploads", content=clip.read_bytes()).json()
    assert sent["bytes"] == clip.stat().st_size
    body = {"source": {"upload_id": sent["upload_id"]}, "upscale": {"model": "lanczos", "scale": 2}}
    assert bob.post("/v1/jobs", json=body).status_code == 422  # another key's upload

    accepted = alice.post("/v1/jobs", json=body)
    assert accepted.status_code == 202 and accepted.json()["state"] == "queued"
    job_id = accepted.json()["id"]
    job = wait(alice, job_id)
    assert job["state"] == "succeeded", job["error"]
    assert (job["result"]["width"], job["result"]["frames"]) == (384, 150)
    output = alice.get(f"/v1/jobs/{job_id}/output")
    assert output.headers["content-type"] == "video/mp4"
    assert len(output.content) == job["result"]["bytes"]
    for path in (f"/v1/jobs/{job_id}", f"/v1/jobs/{job_id}/output"):
        assert bob.get(path).status_code == 404
    assert bob.delete(f"/v1/jobs/{job_id}").status_code == 404


def test_every_route_needs_a_key(world):
    client, *_ = world
    for key in (None, "wrong", ALICE[:-1]):
        visitor = client(key)
        assert visitor.get("/v1/models").status_code == 401
        assert visitor.post("/v1/uploads", content=b"x").status_code == 401
        assert visitor.post("/v1/jobs", json=URL_JOB).status_code == 401
        assert visitor.get("/v1/jobs/x").status_code == 401
    assert client(None).get("/healthz").status_code == 200


@pytest.mark.parametrize("keys", [[], [""], ["short"], [ALICE, "short"]])
def test_weak_configuration_does_not_start(keys):
    with pytest.raises(RuntimeError):
        create_app(MemoryStore(), None, None, keys)


def test_idempotency_key(world):
    client, runner, _ = world
    runner.run = False
    alice, headers = client(ALICE), {"Idempotency-Key": "one"}
    first = alice.post("/v1/jobs", json=URL_JOB, headers=headers).json()
    assert alice.post("/v1/jobs", json=URL_JOB, headers=headers).json()["id"] == first["id"]
    assert len(runner.started) == 1
    changed = {**URL_JOB, "upscale": None}
    assert alice.post("/v1/jobs", json=changed, headers=headers).status_code == 422
    assert client(BOB).post("/v1/jobs", json=URL_JOB, headers=headers).json()["id"] != first["id"]


def test_cancel_before_and_during(world):
    client, runner, store = world
    runner.run = False
    alice = client(ALICE)
    job_id = alice.post("/v1/jobs", json=URL_JOB).json()["id"]
    assert alice.get(f"/v1/jobs/{job_id}/output").status_code == 409
    assert alice.delete(f"/v1/jobs/{job_id}").json()["state"] == "cancelled"
    assert runner.cancelled == [f"handle-{job_id}"]
    # A progress report that was already on its way does not bring the job back.
    service.update(store, job_id, state="running")
    assert alice.get(f"/v1/jobs/{job_id}").json()["state"] == "cancelled"
    runner.work(job_id)
    assert store[f"job:{job_id}"]["state"] == "cancelled"


def test_a_job_whose_worker_died_is_reported(world):
    client, runner, store = world
    runner.run = False
    alice = client(ALICE)
    job_id = alice.post("/v1/jobs", json=URL_JOB).json()["id"]
    store[f"job:{job_id}"]["updated_at"] -= 1000
    assert alice.get(f"/v1/jobs/{job_id}").json()["state"] == "queued"  # old, but still in the queue
    runner.dead = True
    assert alice.get(f"/v1/jobs/{job_id}").json()["state"] == "failed"


def test_errors_reach_the_caller_without_internals(world, monkeypatch):
    client, runner, _ = world
    alice = client(ALICE)
    sent = alice.post("/v1/uploads", content=b"this is not a video").json()
    job = alice.post("/v1/jobs", json={"source": sent and {"upload_id": sent["upload_id"]}}).json()
    failed = wait(alice, job["id"])
    assert failed["state"] == "failed" and str(runner.root) not in failed["error"]

    def broken(*_, **__):
        raise ValueError("secret detail")

    monkeypatch.setattr(service, "run_job", broken)
    monkeypatch.setattr(net, "download", lambda *_, **__: 1)
    failed = wait(alice, alice.post("/v1/jobs", json=URL_JOB).json()["id"])
    assert failed["state"] == "failed" and "secret" not in failed["error"]


@pytest.mark.parametrize("change", [
    {"source": {}}, {"source": {"url": "file:///etc/passwd"}}, {"source": {"upload_id": "../../etc/passwd"}},
    {"upscale": {"model": "nope"}}, {"upscale": {"scale": 9}}, {"upscale": {"scale": 2, "height": 1080}},
    {"typo": 1}, {"output": {"put_url": "http://example.com/x"}},
])
def test_bad_requests_are_refused(world, change):
    client, *_ = world
    assert client(ALICE).post("/v1/jobs", json={**URL_JOB, **change}).status_code == 422


def test_models_are_listed(world):
    client, *_ = world
    listed = {m["id"]: m for m in client(ALICE).get("/v1/models").json()}
    assert {"flashvsr-plus", "relayvsr", "seedvr2-3b", "seedvr2-7b", "realesrgan", "rife"} <= set(listed)
    offered = set(get_args(UpscaleModel))
    assert offered == {key for key, model in listed.items() if model["kind"] == "upscale"}
    assert {listed[key]["variant_of"] for key in offered} - {None} <= offered
    assert all(m["licence"] and m["source"] for m in listed.values())


def test_defaults_are_a_valid_job():
    request = JobRequest.model_validate({"source": {"url": "https://example.com/a.mp4"}})
    assert request.upscale.model == "flashvsr-plus"
