from __future__ import annotations

import pytest
import requests

from app.live import LiveFeed, LiveFeedError, StationState, parse_status


def feed(*stations):
    return {"data": {"stations": list(stations)}}


def station(station_id=1, bikes=3, docks=5):
    return {"station_id": station_id, "num_bikes_available": bikes, "num_docks_available": docks}


def test_parse_reads_bikes_and_docks():
    assert parse_status(feed(station(1, 3, 5), station(2, 0, 9))) == {
        1: StationState(3, 5),
        2: StationState(0, 9),
    }


def test_parse_skips_malformed_stations():
    broken = [{"station_id": 3}, station(4, -1, 5), station(5, None, 5), "text"]

    assert parse_status(feed(station(1), *broken)) == {1: StationState(3, 5)}


@pytest.mark.parametrize("payload", [None, {}, {"data": {}}, feed(), feed({"station_id": 1})])
def test_parse_refuses_a_feed_without_usable_stations(payload):
    with pytest.raises(LiveFeedError):
        parse_status(payload)


class Response:
    def __init__(self, payload):
        self.payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self.payload


def test_feed_is_cached_between_requests(monkeypatch):
    calls = []

    def get(url, timeout):
        calls.append(url)
        return Response(feed(station(1, 3, 5)))

    monkeypatch.setattr(requests, "get", get)
    live = LiveFeed("https://example.org/gbfs/", cache_seconds=60)

    assert live.station(1) == StationState(3, 5)
    assert live.station(2) is None
    assert calls == ["https://example.org/gbfs/station_status.json"]


def test_feed_is_fetched_again_when_the_cache_is_off(monkeypatch):
    calls = []

    def get(url, timeout):
        calls.append(url)
        return Response(feed(station(1, len(calls), 5)))

    monkeypatch.setattr(requests, "get", get)
    live = LiveFeed("https://example.org/gbfs", cache_seconds=-1)

    assert live.station(1) == StationState(1, 5)
    assert live.station(1) == StationState(2, 5)


def test_network_failure_becomes_a_live_feed_error(monkeypatch):
    def get(url, timeout):
        raise requests.ConnectionError("unreachable")

    monkeypatch.setattr(requests, "get", get)

    with pytest.raises(LiveFeedError, match="ConnectionError"):
        LiveFeed("https://example.org/gbfs", cache_seconds=60).station(1)
