"""Build a tiny, deterministic model for tests and for the CI container smoke test.

It has the same interface as the real model (see ml/model.py) but is trained on synthetic
rows for five stations, so it needs no dataset and no registry.

    python -m scripts.make_test_model build/test-model
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import mlflow.pyfunc
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from ml.drift import PROFILE_ARTIFACT, training_profile
from ml.model import VelibForecaster, add_time_columns, build_features, fit_profiles

TEST_STATIONS = (1001, 1002, 1003, 1004, 1005)
TEST_VERSION = "test-1"


def synthetic_rows(seed: int = 0) -> pd.DataFrame:
    """Two weeks of hourly rows where stations empty in the morning and fill in the evening."""
    rng = np.random.default_rng(seed)
    times = pd.date_range("2026-10-05", periods=14 * 24, freq="h", tz="UTC")
    rows = []
    for station in TEST_STATIONS:
        capacity = 20 + 5 * (station % 5)
        bikes = rng.integers(0, capacity + 1, size=len(times))
        rows.append(
            pd.DataFrame(
                {"station_id": station, "bikes": bikes, "docks": capacity - bikes, "ts": times}
            )
        )
    frame = add_time_columns(pd.concat(rows, ignore_index=True))
    tide = np.where(frame["hour_of_day"] < 12, -2.0, 2.0)
    frame["change"] = tide + rng.normal(0, 0.5, size=len(frame))
    return frame


def build_test_model() -> VelibForecaster:
    train = synthetic_rows()
    flow, fill = fit_profiles(train)
    features = build_features(train[["station_id", "bikes", "docks", "ts"]], flow, fill)
    estimator = HistGradientBoostingRegressor(max_iter=20, random_state=0)
    estimator.fit(features, train["change"])
    return VelibForecaster(estimator, flow, fill)


def save_test_model(path: Path, version: str = TEST_VERSION) -> Path:
    if path.exists():
        shutil.rmtree(path)
    model = build_test_model()
    mlflow.pyfunc.save_model(
        path=str(path),
        python_model=model,
        metadata={"version": version, "dataset_version": "synthetic"},
    )
    profile = training_profile(model.features(synthetic_rows()))
    (path / PROFILE_ARTIFACT).write_text(json.dumps(profile), encoding="utf-8")
    return path


if __name__ == "__main__":
    target = Path(sys.argv[1] if len(sys.argv) > 1 else "build/test-model")
    print(f"saved test model to {save_test_model(target)}")
