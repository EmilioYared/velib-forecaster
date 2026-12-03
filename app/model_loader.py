"""Load the model the app serves.

Two backends share one interface:
- RegistryBackend: production. Resolves the `champion` alias in the MLflow Model Registry to a
  concrete version, then loads exactly that version.
- LocalBackend: tests and the CI smoke test. Loads a model saved in a local directory.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import mlflow
import mlflow.pyfunc
import pandas as pd
from mlflow.tracking import MlflowClient

from ml.drift import PROFILE_ARTIFACT

CHALLENGER_ALIAS = "challenger"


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
    # Summary of the training features, the reference for drift. None when the run has none.
    profile: dict[str, Any] | None = None

    def predict(self, station_id: int, bikes: int, docks: int, ts: datetime) -> float:
        """Predicted number of bikes at the station 60 minutes after `ts`."""
        row = pd.DataFrame([{"station_id": station_id, "bikes": bikes, "docks": docks, "ts": ts}])
        return float(self._pyfunc.predict(row)[0])

    def predict_many(self, rows: pd.DataFrame) -> Any:
        """Predictions for many stations at once. `rows` has station_id, bikes, docks, ts."""
        return self._pyfunc.predict(rows)

    def explain(
        self, station_id: int, bikes: int, docks: int, ts: datetime
    ) -> tuple[float, dict[str, float]]:
        """The prediction and the feature values the model saw, for logs and drift."""
        row = pd.DataFrame([{"station_id": station_id, "bikes": bikes, "docks": docks, "ts": ts}])
        predicted = float(self._pyfunc.predict(row)[0])
        try:
            frame = self._pyfunc.unwrap_python_model().features(row)
            features = {name: float(value) for name, value in frame.iloc[0].items()}
        except Exception:
            features = {}
        return predicted, features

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
        profile_path = self.path / PROFILE_ARTIFACT
        profile = None
        if profile_path.exists():
            profile = json.loads(profile_path.read_text(encoding="utf-8"))
        return _wrap(
            pyfunc,
            name=self.name,
            version=str(metadata.get("version", "local")),
            alias=None,
            run_id=None,
            dataset_version=metadata.get("dataset_version"),
            source="local",
            profile=profile,
        )


@dataclass(frozen=True)
class RegistryBackend:
    tracking_uri: str
    name: str
    alias: str

    def load(self) -> LoadedModel:
        return self._load_alias(self.alias)

    def load_challenger(self) -> LoadedModel | None:
        """The version behind the `challenger` alias, or None when there is none."""
        client = MlflowClient(tracking_uri=self.tracking_uri, registry_uri=self.tracking_uri)
        try:
            client.get_model_version_by_alias(self.name, CHALLENGER_ALIAS)
        except Exception:
            return None
        return self._load_alias(CHALLENGER_ALIAS)

    def _load_alias(self, alias: str) -> LoadedModel:
        try:
            client = MlflowClient(tracking_uri=self.tracking_uri, registry_uri=self.tracking_uri)
            approved = client.get_model_version_by_alias(self.name, alias)
            mlflow.set_tracking_uri(self.tracking_uri)
            mlflow.set_registry_uri(self.tracking_uri)
            # Load by version number, not by alias: the alias can move while we download.
            pyfunc = mlflow.pyfunc.load_model(f"models:/{self.name}/{approved.version}")
        except Exception as exc:
            raise ModelLoadError(f"cannot load {self.name}@{alias}: {exc}") from exc
        metadata = pyfunc.metadata.metadata or {}
        tags = approved.tags or {}
        return _wrap(
            pyfunc,
            name=self.name,
            version=str(approved.version),
            alias=alias,
            run_id=approved.run_id,
            dataset_version=tags.get("dataset_version") or metadata.get("dataset_version"),
            source="registry",
            profile=self._profile(approved.run_id),
        )

    @staticmethod
    def _profile(run_id: str | None) -> dict[str, Any] | None:
        """The training profile logged with the model's run. Missing is fine: no drift metric."""
        if not run_id:
            return None
        try:
            path = mlflow.artifacts.download_artifacts(
                run_id=run_id, artifact_path=PROFILE_ARTIFACT
            )
            loaded: dict[str, Any] = json.loads(Path(path).read_text(encoding="utf-8"))
            return loaded
        except Exception:
            return None
