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


def test_secrets_are_not_baked_into_images(monkeypatch):
    monkeypatch.setenv("VIDEOSERVE_API_KEYS", "k")
    monkeypatch.setenv("VIDEOSERVE_WEBHOOK_SECRET", "k")
    monkeypatch.setenv("VIDEOSERVE_MAX_GPUS", "2")
    assert modal_app.settings() == {"VIDEOSERVE_MAX_GPUS": "2"}
