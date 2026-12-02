"""The app must serve the approved version, not the newest one."""

from __future__ import annotations

from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient

from app.model_loader import LocalBackend, ModelLoadError, RegistryBackend
from scripts.make_test_model import build_test_model

NAME = "velib-forecaster-test"


@pytest.fixture
def registry(tmp_path: Path) -> str:
    """A file-based MLflow registry holding two versions of the model."""
    uri = (tmp_path / "mlruns").as_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    for dataset_version in ("v1", "v2"):
        with mlflow.start_run():
            mlflow.pyfunc.log_model(
                artifact_path="model",
                python_model=build_test_model(),
                registered_model_name=NAME,
                metadata={"dataset_version": dataset_version},
            )
    return uri


def versions(uri: str) -> set[str]:
    client = MlflowClient(tracking_uri=uri, registry_uri=uri)
    return {str(version.version) for version in client.search_model_versions(f"name='{NAME}'")}


def test_loads_the_champion_when_a_newer_candidate_exists(registry):
    client = MlflowClient(tracking_uri=registry, registry_uri=registry)
    client.set_registered_model_alias(NAME, "champion", "1")
    assert versions(registry) == {"1", "2"}

    loaded = RegistryBackend(registry, NAME, "champion").load()

    assert loaded.version == "1"
    assert loaded.alias == "champion"
    assert loaded.source == "registry"
    assert loaded.dataset_version == "v1"
    assert loaded.run_id == client.get_model_version(NAME, "1").run_id


def test_follows_the_alias_when_it_moves(registry):
    client = MlflowClient(tracking_uri=registry, registry_uri=registry)
    backend = RegistryBackend(registry, NAME, "champion")

    client.set_registered_model_alias(NAME, "champion", "2")
    assert backend.load().version == "2"

    client.set_registered_model_alias(NAME, "champion", "1")
    assert backend.load().version == "1"


def test_missing_alias_is_a_load_error(registry):
    with pytest.raises(ModelLoadError, match="champion"):
        RegistryBackend(registry, NAME, "champion").load()


def test_unknown_model_name_is_a_load_error(registry):
    with pytest.raises(ModelLoadError):
        RegistryBackend(registry, "no-such-model", "champion").load()


def test_local_backend_reads_the_version_from_the_model(test_model_dir):
    loaded = LocalBackend(test_model_dir, "velib-forecaster").load()

    assert loaded.version == "test-1"
    assert loaded.station_ids == {1001, 1002, 1003, 1004, 1005}
    assert 0 <= loaded.predict(1001, 4, 16, loaded.loaded_at) <= 20


def test_local_backend_without_a_directory_is_a_load_error(tmp_path):
    with pytest.raises(ModelLoadError, match="no model directory"):
        LocalBackend(tmp_path / "missing", "velib-forecaster").load()
