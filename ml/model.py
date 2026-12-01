"""The forecasting model as one MLflow pyfunc: raw station state in, bikes in 60 minutes out.

Feature engineering lives inside the model, so training and serving cannot disagree about it.
The serving app only knows the raw input columns below.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from mlflow.pyfunc import PythonModel

HORIZON_MINUTES = 60
LOCAL_TIMEZONE = "Europe/Paris"

RAW_COLUMNS = ["station_id", "bikes", "docks", "ts"]
FEATURES = ["bikes", "docks", "capacity", "hour", "dow", "fill", "st_fill", "st_flow"]
PROFILE_KEYS = ["station_id", "weekend", "hour_of_day"]


def add_time_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the calendar columns, computed in Paris local time."""
    local = pd.to_datetime(frame["ts"], utc=True).dt.tz_convert(LOCAL_TIMEZONE)
    out = frame.copy()
    out["hour"] = local.dt.hour + local.dt.minute / 60
    out["hour_of_day"] = local.dt.hour
    out["dow"] = local.dt.dayofweek
    out["weekend"] = (out["dow"] >= 5).astype(int)
    out["capacity"] = out["bikes"] + out["docks"]
    out["fill"] = out["bikes"] / out["capacity"].clip(lower=1)
    return out


def fit_profiles(train: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Learn each station's habits from training rows only.

    `train` needs the time columns and `change` (bikes at +60 min minus bikes now).
    Returns the usual change per station, weekend flag and hour, and the usual fill per station.
    """
    flow = train.groupby(PROFILE_KEYS)["change"].mean().rename("st_flow")
    fill = train.groupby("station_id")["fill"].mean().rename("st_fill")
    return flow, fill


def build_features(raw: pd.DataFrame, flow: pd.Series, fill: pd.Series) -> pd.DataFrame:
    """Turn raw rows into the model's feature table. Unknown stations get missing profiles."""
    frame = add_time_columns(raw)
    frame = frame.join(flow, on=PROFILE_KEYS).join(fill, on="station_id")
    return frame[FEATURES]


class VelibForecaster(PythonModel):
    """Predicts the number of bikes at a station 60 minutes after `ts`."""

    def __init__(self, estimator: Any, flow: pd.Series, fill: pd.Series) -> None:
        self.estimator = estimator
        self.flow = flow
        self.fill = fill

    @property
    def station_ids(self) -> frozenset[int]:
        """Stations seen in training. The app refuses any other station."""
        return frozenset(int(station) for station in self.fill.index)

    def predict(self, context: Any, model_input: pd.DataFrame, params: Any = None) -> np.ndarray:
        missing = [column for column in RAW_COLUMNS if column not in model_input.columns]
        if missing:
            raise ValueError(f"missing input columns: {missing}")
        features = build_features(model_input[RAW_COLUMNS], self.flow, self.fill)
        change = self.estimator.predict(features)
        capacity = features["capacity"].to_numpy()
        return np.clip(features["bikes"].to_numpy() + change, 0, capacity)
