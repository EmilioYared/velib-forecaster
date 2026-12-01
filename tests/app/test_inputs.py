"""Group 2: malformed and out-of-range inputs."""

from __future__ import annotations

import pytest

from app.live import StationState
from tests.app.conftest import KNOWN_STATION, UNKNOWN_STATION

WHAT_IF = {"station_id": KNOWN_STATION, "bikes": 3, "docks": 5}


@pytest.mark.parametrize(
    "payload",
    [
        {},
        {"bikes": 3, "docks": 5},
        {"station_id": None},
        {"station_id": "1001"},
        {"station_id": 10.5},
        {"station_id": True},
        {"station_id": 0},
        {"station_id": -4},
        {"station_id": KNOWN_STATION, "bikes": "3", "docks": 5},
        {"station_id": KNOWN_STATION, "bikes": 3.5, "docks": 5},
        {"station_id": KNOWN_STATION, "bikes": -1, "docks": 5},
        {"station_id": KNOWN_STATION, "bikes": 3, "docks": -1},
        {"station_id": KNOWN_STATION, "bikes": 151, "docks": 0},
        {"station_id": KNOWN_STATION, "bikes": 0, "docks": 100000},
        {"station_id": KNOWN_STATION, "bikes": 0, "docks": 0},
        {"station_id": KNOWN_STATION, "bikes": 3},
        {"station_id": KNOWN_STATION, "docks": 3},
        {"station_id": KNOWN_STATION, "bikes": 3, "docks": 5, "weather": "rain"},
    ],
)
def test_invalid_body_is_rejected_with_422(client, payload):
    response = client.post("/predict", json=payload)

    assert response.status_code == 422
    assert response.json()["detail"]


@pytest.mark.parametrize("body", ["", "not json", "[1, 2, 3]", "1001", "{broken"])
def test_body_that_is_not_a_json_object_is_rejected(client, body):
    response = client.post("/predict", content=body, headers={"Content-Type": "application/json"})

    assert response.status_code == 422


def test_unknown_station_is_a_404_that_names_the_station(client):
    response = client.post("/predict", json={**WHAT_IF, "station_id": UNKNOWN_STATION})

    assert response.status_code == 404
    assert str(UNKNOWN_STATION) in response.json()["detail"]


def test_unknown_station_is_refused_before_the_live_feed_is_used(client, live):
    live.down = True

    assert client.post("/predict", json={"station_id": UNKNOWN_STATION}).status_code == 404


def test_station_missing_from_the_live_feed_is_a_409(client, live):
    live.states.clear()

    response = client.post("/predict", json={"station_id": KNOWN_STATION})

    assert response.status_code == 409
    assert "not reporting" in response.json()["detail"]


def test_station_with_no_bikes_and_no_docks_in_the_feed_is_a_409(client, live):
    live.states[KNOWN_STATION] = StationState(bikes=0, docks=0)

    assert client.post("/predict", json={"station_id": KNOWN_STATION}).status_code == 409


def test_live_feed_outage_is_a_503_and_what_if_still_works(client, live):
    live.down = True

    assert client.post("/predict", json={"station_id": KNOWN_STATION}).status_code == 503
    assert client.post("/predict", json=WHAT_IF).status_code == 200


def test_wrong_method_is_rejected(client):
    assert client.get("/predict").status_code == 405
