from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ml.model import FEATURES, add_time_columns, build_features, fit_profiles
from scripts.make_test_model import build_test_model


def raw(**overrides):
    row = {"station_id": 1001, "bikes": 4, "docks": 16, "ts": "2026-10-12T07:30:00+00:00"}
    return pd.DataFrame([{**row, **overrides}])


def test_time_columns_use_paris_local_time():
    summer = add_time_columns(raw(ts="2026-10-12T07:30:00+00:00")).iloc[0]
    winter = add_time_columns(raw(ts="2026-11-02T07:30:00+00:00")).iloc[0]

    assert (summer["hour"], summer["hour_of_day"]) == (9.5, 9)
    assert (winter["hour"], winter["hour_of_day"]) == (8.5, 8)


def test_weekend_flag_follows_the_local_day():
    friday_evening_utc = add_time_columns(raw(ts="2026-10-09T22:30:00+00:00")).iloc[0]

    assert friday_evening_utc["dow"] == 5
    assert friday_evening_utc["weekend"] == 1


def test_capacity_and_fill():
    row = add_time_columns(raw(bikes=5, docks=15)).iloc[0]

    assert row["capacity"] == 20
    assert row["fill"] == 0.25


def test_profiles_are_averages_of_the_training_rows():
    train = add_time_columns(
        pd.DataFrame(
            {
                "station_id": [1, 1, 2],
                "bikes": [2, 6, 10],
                "docks": [8, 4, 10],
                "ts": ["2026-10-12T07:00:00+00:00"] * 3,
            }
        )
    )
    train["change"] = [-3.0, -1.0, 4.0]

    flow, fill = fit_profiles(train)

    assert flow.loc[(1, 0, 9)] == -2.0
    assert flow.loc[(2, 0, 9)] == 4.0
    assert fill.loc[1] == pytest.approx(0.4)


def test_unknown_station_gets_missing_profile_features():
    model = build_test_model()

    features = build_features(raw(station_id=42), model.flow, model.fill)

    assert list(features.columns) == FEATURES
    assert features[["st_fill", "st_flow"]].isna().all().all()


def test_prediction_is_clipped_to_the_station():
    model = build_test_model()
    rows = pd.concat([raw(bikes=0, docks=20), raw(bikes=20, docks=0), raw(bikes=1, docks=0)])

    predicted = model.predict(None, rows)

    assert predicted.shape == (3,)
    assert np.all(predicted >= 0)
    assert np.all(predicted <= np.array([20, 20, 1]))


def test_missing_input_column_is_refused():
    model = build_test_model()

    with pytest.raises(ValueError, match="docks"):
        model.predict(None, raw().drop(columns=["docks"]))


def test_test_model_is_deterministic():
    first, second = build_test_model(), build_test_model()

    assert first.predict(None, raw())[0] == second.predict(None, raw())[0]
    assert first.station_ids == {1001, 1002, 1003, 1004, 1005}
