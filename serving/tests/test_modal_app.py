"""Checks that need the modal package but no account."""

import pytest

modal = pytest.importorskip("modal")

import modal_app  # noqa: E402
from videoserve import registry  # noqa: E402


@pytest.mark.parametrize("error,lost", [
    (TimeoutError(), False), (modal.exception.ConnectionError("x"), False),
    (modal.exception.FunctionTimeoutError("x"), True), (modal.exception.OutputExpiredError("x"), True),
    (RuntimeError("crash"), True), (None, True),
])
def test_only_a_finished_call_counts_as_lost(monkeypatch, error, lost):
    class Call:
        def get(self, timeout):
            if error:
                raise error

    monkeypatch.setattr(modal.FunctionCall, "from_id", lambda _: Call())
    assert modal_app.ModalRunner().lost("fc-1") is lost


def test_every_model_has_a_pool():
    assert {spec.worker for spec in registry.MODELS.values()} <= {*modal_app.POOLS, "cpu"}


def test_smaller_weights_get_the_cheaper_gpu(monkeypatch):
    calls = []

    class Pool:
        def with_options(self, **options):
            calls.append(options["gpu"])
            return self

        def __call__(self, model):
            return model

    monkeypatch.setattr(modal_app, "POOLS", dict.fromkeys(modal_app.POOLS, Pool()))
    assert modal_app.pool_for("recavsr") == "recavsr" and not calls
    assert modal_app.pool_for("recavsr-int8") == "recavsr-int8" and calls == [modal_app.SMALL_GPU]


def test_secrets_are_not_baked_into_images(monkeypatch):
    monkeypatch.setenv("VIDEOSERVE_API_KEYS", "k")
    monkeypatch.setenv("VIDEOSERVE_WEBHOOK_SECRET", "k")
    monkeypatch.setenv("VIDEOSERVE_MAX_GPUS", "2")
    assert modal_app.settings() == {"VIDEOSERVE_MAX_GPUS": "2"}
