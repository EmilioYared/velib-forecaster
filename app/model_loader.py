"""Load the model the app serves.

Two backends share one interface:
- RegistryBackend: production. Resolves the `champion` alias in the MLflow Model Registry to a
  concrete version, then loads exactly that version.
- LocalBackend: tests and the CI smoke test. Loads a model saved in a local directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow.tracking import MlflowClient


class ModelLoadError(RuntimeError):
    """The model could not be loaded. The app stays not ready."""


@dataclass(frozen=True)
class LoadedModel:
    name: str
    version: str
    alias: str | None
    run_id: str | None
    dataset_version: str | None
    source: str
    loaded_at: datetime
    station_ids: frozenset[int]
    _pyfunc: Any

    def predict(self, station_id: int, bikes: int, docks: int, ts: datetime) -> float:
        """Predicted number of bikes at the station 60 minutes after `ts`."""
        row = pd.DataFrame([{"station_id": station_id, "bikes": bikes, "docks": docks, "ts": ts}])
        return float(self._pyfunc.predict(row)[0])

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "version": self.version,
            "alias": self.alias,
            "run_id": self.run_id,
            "dataset_version": self.dataset_version,
            "source": self.source,
            "loaded_at": self.loaded_at.isoformat(),
            "stations": len(self.station_ids),
        }


class ModelBackend(Protocol):
    def load(self) -> LoadedModel: ...


def _wrap(pyfunc: Any, **fields: Any) -> LoadedModel:
    python_model = pyfunc.unwrap_python_model()
    station_ids = getattr(python_model, "station_ids", None)
    if not station_ids:
        raise ModelLoadError("the model does not list the stations it knows")
    return LoadedModel(
        loaded_at=datetime.now(UTC),
        station_ids=frozenset(station_ids),
        _pyfunc=pyfunc,
        **fields,
    )


@dataclass(frozen=True)
class LocalBackend:
    path: Path
    name: str

    def load(self) -> LoadedModel:
        if not self.path.is_dir():
            raise ModelLoadError(f"no model directory at {self.path}")
        try:
            pyfunc = mlflow.pyfunc.load_model(str(self.path))
        except Exception as exc:
            raise ModelLoadError(f"cannot load local model: {exc}") from exc
        metadata = pyfunc.metadata.metadata or {}
        return _wrap(
            pyfunc,
            name=self.name,
            version=str(metadata.get("version", "local")),
            alias=None,
            run_id=None,
            dataset_version=metadata.get("dataset_version"),
            source="local",
        )


@dataclass(frozen=True)
class RegistryBackend:
    tracking_uri: str
    name: str
    alias: str

    def load(self) -> LoadedModel:
        try:
            client = MlflowClient(tracking_uri=self.tracking_uri, registry_uri=self.tracking_uri)
            approved = client.get_model_version_by_alias(self.name, self.alias)
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_registry_uri(self.tracking_uri)
            # Load by version number, not by alias: the alias can move while we download.
            pyfunc = mlflow.pyfunc.load_model(f"models:/{self.name}/{approved.version}")
        except Exception as exc:
            raise ModelLoadError(f"cannot load {self.name}@{self.alias}: {exc}") from exc
        metadata = pyfunc.metadata.metadata or {}
        tags = approved.tags or {}
        return _wrap(
            pyfunc,
            name=self.name,
            version=str(approved.version),
            alias=self.alias,
            run_id=approved.run_id,
            dataset_version=tags.get("dataset_version") or metadata.get("dataset_version"),
            source="registry",
        )
