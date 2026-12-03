"""The web page and the station catalogue behind it."""

from __future__ import annotations

import pytest
import requests

from app.live import LiveFeed, LiveFeedError, StationInfo, parse_information
from tests.app.conftest import KNOWN_STATION, UNKNOWN_STATION


def test_home_page_is_the_web_app(client):
    response = client.get("/")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "<title>Vélib' Forecaster</title>" in response.text
    for hook in ("search", "predict-live", "predict-whatif", "model-badge", "accuracy", "map"):
        assert f'data-testid="{hook}"' in response.text


def test_page_never_builds_html_from_data(client):
    """Station names come from an external feed, so the page must not use innerHTML."""
    assert "innerHTML" not in client.get("/").text


def test_stations_lists_only_what_the_model_knows(client):
    body = client.get("/stations").json()

    assert [station["station_id"] for station in body] == [KNOWN_STATION, 1002]
    assert UNKNOWN_STATION not in {station["station_id"] for station in body}
    assert body[0] == {
        "station_id": KNOWN_STATION,
        "name": "Bastille - Test",
        "lat": 48.853,
        "lon": 2.369,
        "capacity": 20,
    }


def test_stations_is_a_503_when_the_feed_is_down(client, live):
    live.down = True

    assert client.get("/stations").status_code == 503


def information(*stations):
    return {"data": {"stations": list(stations)}}


def entry(**overrides):
    return {"station_id": 1, "name": "A", "lat": 48.8, "lon": 2.3, "capacity": 20, **overrides}


def test_information_is_parsed():
    assert parse_information(information(entry())) == [StationInfo(1, "A", 48.8, 2.3, 20)]


def test_malformed_entries_are_skipped():
    broken = [entry(lat="north"), {"station_id": 3}, "text", entry(station_id=None)]

    assert parse_information(information(entry(station_id=9), *broken)) == [
        StationInfo(9, "A", 48.8, 2.3, 20)
    ]


@pytest.mark.parametrize("payload", [None, {}, {"data": {}}, information()])
def test_unusable_information_is_refused(payload):
    with pytest.raises(LiveFeedError):
        parse_information(payload)


def test_catalogue_is_downloaded_once(monkeypatch):
    calls = []

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return information(entry())

    def get(url, timeout):
        calls.append(url)
        return Response()

    monkeypatch.setattr(requests, "get", get)
    feed = LiveFeed("https://example.org/gbfs", cache_seconds=60)

    assert feed.catalog() == feed.catalog()
    assert calls == ["https://example.org/gbfs/station_information.json"]
