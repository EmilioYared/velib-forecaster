from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from ml.drift import DRIFT_FEATURES, DRIFT_THRESHOLD, compare, psi, training_profile
from scripts.make_test_model import build_test_model, synthetic_rows


@pytest.fixture(scope="module")
def features() -> pd.DataFrame:
    return build_test_model().features(synthetic_rows())


@pytest.fixture(scope="module")
def profile(features):
    return training_profile(features)


def rows(frame: pd.DataFrame) -> list[dict]:
    return frame[DRIFT_FEATURES].to_dict(orient="records")


def test_profile_covers_the_monitored_features(profile, features):
    assert set(profile["features"]) == set(DRIFT_FEATURES)
    assert profile["rows"] == len(features)
    assert profile["threshold"] == DRIFT_THRESHOLD == 0.20
    for reference in profile["features"].values():
        assert len(reference["shares"]) == len(reference["edges"]) + 1
        assert sum(reference["shares"]) == pytest.approx(1.0)


def test_time_features_are_not_monitored():
    assert "hour" not in DRIFT_FEATURES
    assert "dow" not in DRIFT_FEATURES


def test_training_data_has_no_drift_against_itself(profile, features):
    drift = compare(profile, rows(features))

    assert max(drift.values()) < 0.001


def test_a_random_sample_of_training_data_stays_under_the_threshold(profile, features):
    drift = compare(profile, rows(features.sample(500, random_state=1)))

    assert max(drift.values()) < DRIFT_THRESHOLD


def test_emptied_stations_drift_on_the_features_that_changed(profile):
    shifted = synthetic_rows()
    total = shifted["bikes"] + shifted["docks"]
    shifted["bikes"] = (shifted["bikes"] * 0.2).round().astype(int)
    shifted["docks"] = total - shifted["bikes"]

    drift = compare(profile, rows(build_test_model().features(shifted).sample(500, random_state=1)))

    assert drift["bikes"] > DRIFT_THRESHOLD
    assert drift["fill"] > DRIFT_THRESHOLD
    assert drift["capacity"] < DRIFT_THRESHOLD
    assert drift["st_fill"] < DRIFT_THRESHOLD


def test_missing_values_count_as_drift(profile, features):
    window = rows(features.sample(200, random_state=2))
    for row in window[:100]:
        row["st_flow"] = math.nan

    assert compare(profile, window)["st_flow"] > DRIFT_THRESHOLD


def test_psi_is_zero_for_identical_shares():
    reference = {"edges": [5.0], "shares": [0.5, 0.5], "missing": 0.0}

    assert psi(reference, [1.0, 9.0]) == pytest.approx(0.0, abs=1e-9)


def test_psi_grows_with_the_shift():
    reference = {"edges": [5.0], "shares": [0.5, 0.5], "missing": 0.0}

    small = psi(reference, [1.0] * 6 + [9.0] * 4)
    large = psi(reference, [1.0] * 10)

    assert 0 < small < DRIFT_THRESHOLD < large


def test_empty_window_has_no_drift():
    reference = {"edges": [5.0], "shares": [0.5, 0.5], "missing": 0.0}

    assert psi(reference, []) == 0.0


def test_constant_feature_gets_a_single_bin():
    frame = {name: np.full(50, 3.0) for name in DRIFT_FEATURES}

    profile = training_profile(frame)

    assert profile["features"]["bikes"]["edges"] == [3.0]
    assert compare(profile, [{name: 3.0 for name in DRIFT_FEATURES}])["bikes"] == pytest.approx(0)
