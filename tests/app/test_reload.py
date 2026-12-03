"""POST /admin/reload: the model refresh used after a promotion or a rollback."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.model_loader import LoadedModel, LocalBackend, ModelLoadError
from app.settings import Settings
from tests.app.conftest import KNOWN_STATION

TOKEN = "test-admin-token"
WHAT_IF = {"station_id": KNOWN_STATION, "bikes": 3, "docks": 5}


class SwitchableBackend:
    """Serves whatever version the test says the champion is, or fails on demand."""

    def __init__(self, model_dir: Path) -> None:
        self._backend = LocalBackend(path=model_dir, name="velib-forecaster")
        self.version = "1"
        self.fail_with: str | None = None

    def load(self) -> LoadedModel:
        if self.fail_with:
            raise ModelLoadError(self.fail_with)
        return replace(self._backend.load(), version=self.version)


@pytest.fixture
def backend(test_model_dir: Path) -> SwitchableBackend:
    return SwitchableBackend(test_model_dir)


@pytest.fixture
def admin(test_model_dir: Path, backend: SwitchableBackend, live):
    settings = Settings(
        _env_file=None, model_source="local", model_path=test_model_dir, admin_token=TOKEN
    )
    with TestClient(create_app(settings, backend=backend, live=live)) as client:
        yield client


def reload(client: TestClient, token: str | None = TOKEN):
    headers = {"X-Admin-Token": token} if token is not None else {}
    return client.post("/admin/reload", headers=headers)


def test_reload_switches_to_the_new_champion(admin, backend):
    assert admin.get("/model-info").json()["version"] == "1"
    backend.version = "2"

    response = reload(admin)

    assert response.status_code == 200
    assert response.json() == {"status": "reloaded", "previous_version": "1", "model_version": "2"}
    assert admin.get("/model-info").json()["version"] == "2"
    assert admin.get("/ready").json()["model_version"] == "2"
    assert admin.post("/predict", json=WHAT_IF).json()["model"]["version"] == "2"


def test_reload_can_go_back_to_an_earlier_version(admin, backend):
    backend.version = "2"
    reload(admin)
    backend.version = "1"

    assert reload(admin).json()["model_version"] == "1"
    assert admin.post("/predict", json=WHAT_IF).json()["model"]["version"] == "1"


def test_failed_reload_keeps_serving_the_previous_model(admin, backend):
    backend.fail_with = "registry unreachable"

    response = reload(admin)

    assert response.status_code == 502
    assert response.json() == {
        "status": "reload_failed",
        "reason": "registry unreachable",
        "previous_version": "1",
        "model_version": "1",
    }
    assert admin.get("/ready").status_code == 200
    assert admin.post("/predict", json=WHAT_IF).json()["model"]["version"] == "1"


def test_reload_recovers_after_a_failure(admin, backend):
    backend.fail_with = "registry unreachable"
    reload(admin)
    backend.fail_with, backend.version = None, "3"

    assert reload(admin).json()["model_version"] == "3"


@pytest.mark.parametrize("token", [None, "", "wrong", TOKEN + "x", TOKEN.upper()])
def test_reload_needs_the_right_token(admin, backend, token):
    backend.version = "2"

    response = reload(admin, token)

    assert response.status_code == 401
    assert TOKEN not in response.text
    assert admin.get("/model-info").json()["version"] == "1"


def test_reload_is_disabled_without_a_configured_token(client):
    response = client.post("/admin/reload", headers={"X-Admin-Token": "anything"})

    assert response.status_code == 403
    assert "disabled" in response.json()["detail"]


@pytest.mark.parametrize("configured", ["", "   ", "	"])
@pytest.mark.parametrize("sent", [None, "", "   "])
def test_an_empty_configured_token_never_opens_the_endpoint(test_model_dir, live, configured, sent):
    """Regression: an empty ADMIN_TOKEN used to match a request that sent no token."""
    settings = Settings(
        _env_file=None, model_source="local", model_path=test_model_dir, admin_token=configured
    )
    assert settings.admin_token is None
    backend = LocalBackend(path=test_model_dir, name="velib-forecaster")
    with TestClient(create_app(settings, backend=backend, live=live)) as client:
        headers = {"X-Admin-Token": sent} if sent is not None else {}

        assert client.post("/admin/reload", headers=headers).status_code == 403


def test_empty_token_from_the_environment_disables_reload(test_model_dir, monkeypatch):
    monkeypatch.setenv("ADMIN_TOKEN", "")
    settings = Settings(_env_file=None, model_source="local", model_path=test_model_dir)

    assert settings.admin_token is None


def test_token_is_not_shown_by_the_settings(test_model_dir):
    settings = Settings(
        _env_file=None, model_source="local", model_path=test_model_dir, admin_token=TOKEN
    )

    assert TOKEN not in repr(settings)


def test_health_reports_the_build_revision(test_model_dir, live):
    settings = Settings(
        _env_file=None, model_source="local", model_path=test_model_dir, app_revision="abc123"
    )
    backend = LocalBackend(path=test_model_dir, name="velib-forecaster")
    with TestClient(create_app(settings, backend=backend, live=live)) as client:
        assert client.get("/health").json() == {"status": "ok", "revision": "abc123"}
