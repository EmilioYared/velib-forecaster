from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from collector.feed import FeedError, build_snapshot


def build(status, information, fetched_at, **overrides):
    overrides.setdefault("min_stations", 1)
    return build_snapshot(status, information, fetched_at, **overrides)


class TestParsing:
    def test_real_fixture_is_parsed(self, status_feed, information_feed, fetched_at):
        snapshot = build(status_feed, information_feed, fetched_at)

        assert len(snapshot.stations) == 5
        assert snapshot.rejected == 0
        first, raw = snapshot.stations[0], status_feed["data"]["stations"][0]
        assert first.station_id == raw["station_id"]
        assert first.mechanical + first.ebike == raw["num_bikes_available"]
        assert first.docks == raw["num_docks_available"]
        assert first.capacity == information_feed["data"]["stations"][0]["capacity"]
        assert first.is_renting is True

    def test_snapshot_serialises_to_plain_json_types(
        self, status_feed, information_feed, fetched_at
    ):
        payload = build(status_feed, information_feed, fetched_at).to_dict()

        assert payload["fetched_at"].endswith("+00:00")
        assert payload["feed_updated_at"] == status_feed["lastUpdatedOther"]
        assert set(payload["stations"][0]) == {
            "station_id",
            "station_code",
            "mechanical",
            "ebike",
            "docks",
            "capacity",
            "is_installed",
            "is_renting",
            "is_returning",
            "last_reported",
        }

    def test_naive_timestamp_is_refused(self, status_feed, information_feed):
        with pytest.raises(ValueError, match="timezone-aware"):
            build(status_feed, information_feed, datetime(2026, 12, 1, 12, 0))


class TestMalformedStations:
    @pytest.mark.parametrize(
        "change",
        [
            {"num_docks_available": -1},
            {"num_docks_available": "12"},
            {"num_docks_available": True},
            {"num_bikes_available_types": None},
            {"num_bikes_available_types": [{"mechanical": 3}]},
            {"num_bikes_available_types": [{"mechanical": -2}, {"ebike": 1}]},
            {"station_id": "abc"},
            {"last_reported": None},
        ],
    )
    def test_one_bad_station_is_dropped_and_counted(self, make_feeds, fetched_at, change):
        status, information = make_feeds(40)
        status["data"]["stations"][7].update(change)

        snapshot = build(status, information, fetched_at)

        assert len(snapshot.stations) == 39
        assert snapshot.rejected == 1

    def test_missing_field_drops_the_station(self, make_feeds, fetched_at):
        status, information = make_feeds(40)
        del status["data"]["stations"][0]["num_docks_available"]

        assert build(status, information, fetched_at).rejected == 1

    def test_station_without_capacity_is_dropped(self, make_feeds, fetched_at):
        status, information = make_feeds(40)
        information["data"]["stations"].pop()

        snapshot = build(status, information, fetched_at)

        assert len(snapshot.stations) == 39
        assert snapshot.rejected == 1

    def test_duplicate_station_is_kept_once(self, make_feeds, fetched_at):
        status, information = make_feeds(40)
        status["data"]["stations"].append(dict(status["data"]["stations"][0]))

        snapshot = build(status, information, fetched_at)

        assert len(snapshot.stations) == 40
        assert snapshot.rejected == 1


class TestFeedRejected:
    def test_empty_feed(self, make_feeds, fetched_at):
        status, information = make_feeds(0)

        with pytest.raises(FeedError, match="only 0 valid stations"):
            build_snapshot(status, information, fetched_at)

    def test_too_few_stations(self, make_feeds, fetched_at):
        status, information = make_feeds(999)

        with pytest.raises(FeedError, match="only 999 valid stations"):
            build_snapshot(status, information, fetched_at)

    def test_full_size_feed_is_accepted(self, make_feeds, fetched_at):
        status, information = make_feeds(1000)

        assert len(build_snapshot(status, information, fetched_at).stations) == 1000

    def test_too_many_malformed_stations(self, make_feeds, fetched_at):
        status, information = make_feeds(100)
        for station in status["data"]["stations"][:6]:
            station["num_docks_available"] = -1

        with pytest.raises(FeedError, match="6 of 100 stations are malformed"):
            build(status, information, fetched_at)

    def test_malformed_share_at_the_limit_is_accepted(self, make_feeds, fetched_at):
        status, information = make_feeds(100)
        for station in status["data"]["stations"][:5]:
            station["num_docks_available"] = -1

        assert build(status, information, fetched_at).rejected == 5

    @pytest.mark.parametrize(
        "status",
        [None, [], {}, {"data": {}}, {"data": {"stations": "none"}}, {"data": None}],
    )
    def test_wrong_shape(self, status, information_feed, fetched_at):
        with pytest.raises(FeedError, match="station_status"):
            build(status, information_feed, fetched_at)

    def test_missing_update_time(self, status_feed, information_feed, fetched_at):
        del status_feed["lastUpdatedOther"]

        with pytest.raises(FeedError, match="lastUpdatedOther"):
            build(status_feed, information_feed, fetched_at)

    def test_stale_feed(self, status_feed, information_feed, fetched_at):
        with pytest.raises(FeedError, match="stale"):
            build(status_feed, information_feed, fetched_at + timedelta(hours=2))
