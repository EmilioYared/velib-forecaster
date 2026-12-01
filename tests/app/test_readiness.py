"""Group 3: readiness before and after the model is loaded."""

from __future__ import annotations

import time
from dataclasses import replace
from pathlib import Path

from fastapi.testclient import TestClient

from app.main import ModelState, create_app
from app.model_loader import LoadedModel, LocalBackend, ModelLoadError
from tests.app.conftest import KNOWN_STATION

WHAT_IF = {"station_id": KNOWN_STATION, "bikes": 3, "docks": 5}


class FlakyBackend:
    """Fails a set number of times, then loads the real test model."""

    def __init__(self, model_dir: Path, failures: int) -> None:
        self._backend = LocalBackend(path=model_dir, name="velib-forecaster")
        self.failures = failures
        self.calls = 0

    def load(self) -> LoadedModel:
        self.calls += 1
        if self.calls <= self.failures:
            raise ModelLoadError("registry unreachable")
        return self._backend.load()


class Exploding:
    def predict(self, rows):
        raise RuntimeError("corrupted weights")


class BrokenModelBackend:
    """Loads a model that cannot predict."""

    def __init__(self, model_dir: Path) -> None:
        self._backend = LocalBackend(path=model_dir, name="velib-forecaster")

    def load(self) -> LoadedModel:
        return replace(self._backend.load(), _pyfunc=Exploding())


def test_ready_once_the_model_is_loaded(client):
    response = client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {"status": "ready", "model_version": "test-1"}


def test_not_ready_while_the_model_cannot_be_loaded(settings, test_model_dir, live):
    backend = FlakyBackend(test_model_dir, failures=10_000)

    with TestClient(create_app(settings, backend=backend, live=live)) as client:
        ready = client.get("/ready")
        assert ready.status_code == 503
        assert ready.json() == {"status": "not_ready", "reason": "registry unreachable"}
        assert client.get("/health").status_code == 200
        assert client.get("/model-info").status_code == 503
        assert client.post("/predict", json=WHAT_IF).status_code == 503


def test_becomes_ready_when_the_registry_comes_back(settings, test_model_dir, live):
    backend = FlakyBackend(test_model_dir, failures=2)

    with TestClient(create_app(settings, backend=backend, live=live)) as client:
        assert client.get("/ready").status_code == 503
        deadline = time.monotonic() + 5
        while client.get("/ready").status_code != 200 and time.monotonic() < deadline:
            time.sleep(0.05)

        assert client.get("/ready").status_code == 200
        assert backend.calls == 3
        assert client.post("/predict", json=WHAT_IF).status_code == 200


def test_a_model_that_cannot_predict_never_becomes_ready(settings, test_model_dir, live):
    backend = BrokenModelBackend(test_model_dir)

    with TestClient(create_app(settings, backend=backend, live=live)) as client:
        ready = client.get("/ready")

        assert ready.status_code == 503
        assert "corrupted weights" in ready.json()["reason"]


def test_failed_reload_keeps_the_model_that_was_serving(test_model_dir):
    backend = FlakyBackend(test_model_dir, failures=0)
    state = ModelState(backend)
    assert state.load() is True
    serving = state.model

    backend.failures = 10_000
    assert state.load() is False

    assert state.model is serving
    assert state.last_error == "registry unreachable"


def test_model_info_describes_the_loaded_model(client):
    info = client.get("/model-info").json()

    assert info["name"] == "velib-forecaster"
    assert info["version"] == "test-1"
    assert info["source"] == "local"
    assert info["dataset_version"] == "synthetic"
    assert info["stations"] == 5
    assert info["loaded_at"].endswith("+00:00")


def test_health_does_not_depend_on_the_model(client):
    assert client.get("/health").json() == {"status": "ok"}
