from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.settings import Settings

VARIABLES = (
    "MODEL_SOURCE",
    "MODEL_NAME",
    "MODEL_ALIAS",
    "MLFLOW_TRACKING_URI",
    "MODEL_PATH",
    "MODEL_RETRY_SECONDS",
)


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in VARIABLES:
        monkeypatch.delenv(name, raising=False)


def test_registry_is_the_default_and_needs_a_tracking_uri():
    with pytest.raises(ValidationError, match="MLFLOW_TRACKING_URI is required"):
        Settings(_env_file=None)


def test_registry_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://example.org/repo.mlflow")
    monkeypatch.setenv("MODEL_NAME", "velib-forecaster-staging")

    settings = Settings(_env_file=None)

    assert settings.model_source == "registry"
    assert settings.model_name == "velib-forecaster-staging"
    assert settings.model_alias == "champion"


def test_local_source_needs_a_path(monkeypatch):
    monkeypatch.setenv("MODEL_SOURCE", "local")

    with pytest.raises(ValidationError, match="MODEL_PATH is required"):
        Settings(_env_file=None)


def test_unknown_source_is_refused(monkeypatch):
    monkeypatch.setenv("MODEL_SOURCE", "s3")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


@pytest.mark.parametrize("value", ["0", "-5", "soon"])
def test_retry_interval_must_be_a_positive_number(monkeypatch, value):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "https://example.org/repo.mlflow")
    monkeypatch.setenv("MODEL_RETRY_SECONDS", value)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)
