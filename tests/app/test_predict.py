"""Group 1: successful predictions and their output format."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from tests.app.conftest import KNOWN_STATION

WHAT_IF = {"station_id": KNOWN_STATION, "bikes": 4, "docks": 16}


def test_what_if_prediction_has_the_documented_fields(client):
    response = client.post("/predict", json=WHAT_IF)

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {
        "station_id",
        "current_bikes",
        "capacity",
        "predicted_bikes",
        "horizon_minutes",
        "predicted_for",
        "input_source",
        "model",
    }
    assert body["station_id"] == KNOWN_STATION
    assert body["current_bikes"] == 4
    assert body["capacity"] == 20
    assert body["horizon_minutes"] == 60
    assert body["input_source"] == "request"


def test_prediction_reports_the_model_that_answered(client):
    body = client.post("/predict", json=WHAT_IF).json()

    assert body["model"] == {"name": "velib-forecaster", "version": "test-1"}
    assert body["model"]["version"] == client.get("/model-info").json()["version"]


@pytest.mark.parametrize(("bikes", "docks"), [(0, 20), (20, 0), (10, 10), (1, 0), (0, 1), (150, 0)])
def test_prediction_stays_between_zero_and_capacity(client, bikes, docks):
    payload = {"station_id": KNOWN_STATION, "bikes": bikes, "docks": docks}

    body = client.post("/predict", json=payload).json()

    assert 0 <= body["predicted_bikes"] <= bikes + docks
    assert round(body["predicted_bikes"], 1) == body["predicted_bikes"]


def test_prediction_time_is_one_hour_ahead_in_utc(client):
    before = datetime.now(UTC)

    body = client.post("/predict", json=WHAT_IF).json()

    predicted_for = datetime.fromisoformat(body["predicted_for"])
    assert predicted_for.utcoffset() == timedelta(0)
    assert timedelta(minutes=59) < predicted_for - before < timedelta(minutes=61)


def test_live_prediction_uses_the_feed(client):
    body = client.post("/predict", json={"station_id": KNOWN_STATION}).json()

    assert body["input_source"] == "live"
    assert body["current_bikes"] == 7
    assert body["capacity"] == 20


def test_same_input_gives_the_same_prediction(client):
    first = client.post("/predict", json=WHAT_IF).json()
    second = client.post("/predict", json=WHAT_IF).json()

    assert first["current_bikes"] == second["current_bikes"] == 4
    assert abs(first["predicted_bikes"] - second["predicted_bikes"]) <= 0.1
