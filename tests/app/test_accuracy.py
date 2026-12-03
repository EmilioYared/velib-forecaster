"""Live accuracy from the collector's snapshots."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.accuracy import AccuracyMonitor, AzureSnapshots, pick_pair, score, snapshot_time
from app.main import create_app
from app.model_loader import LocalBackend
from app.observability import Metrics
from app.settings import Settings

NOW = datetime(2026, 12, 3, 12, 20, tzinfo=UTC)


def name(day: str, hhmm: str) -> str:
    return f"raw/{day}/{hhmm}.json.gz"


def snapshot(fetched_at: str, bikes: dict[int, int], size: int = 20, **flags: bool) -> dict:
    return {
        "fetched_at": fetched_at,
        "stations": [
            {
                "station_id": station,
                "mechanical": count,
                "ebike": 0,
                "docks": size - count,
                "is_installed": flags.get("is_installed", True),
                "is_renting": flags.get("is_renting", True),
            }
            for station, count in bikes.items()
        ],
    }


class FakeStore:
    def __init__(self, snapshots: dict[str, dict]) -> None:
        self.snapshots = snapshots
        self.reads: list[str] = []
        self.fail = False

    def names(self, prefix: str) -> list[str]:
        if self.fail:
            raise RuntimeError("snapshot store answered HTTP 403")
        return [item for item in self.snapshots if item.startswith(prefix)]

    def read(self, item: str) -> dict:
        self.reads.append(item)
        return self.snapshots[item]


EARLIER = name("2026/12/03", "1107")
LATEST = name("2026/12/03", "1207")


@pytest.fixture
def store() -> FakeStore:
    return FakeStore(
        {
            EARLIER: snapshot("2026-12-03T11:07:30+00:00", {1001: 10, 1002: 4, 1003: 16, 7777: 5}),
            name("2026/12/03", "1137"): snapshot("2026-12-03T11:37:30+00:00", {1001: 9}),
            LATEST: snapshot("2026-12-03T12:07:30+00:00", {1001: 8, 1002: 4, 1003: 19, 7777: 9}),
        }
    )


@pytest.fixture
def model(test_model_dir: Path):
    return LocalBackend(test_model_dir, "velib-forecaster").load()


class TestPickPair:
    def test_latest_and_the_snapshot_an_hour_before(self, store):
        assert pick_pair(list(store.snapshots)) == (EARLIER, LATEST)

    def test_a_few_minutes_of_jitter_are_accepted(self):
        names = [name("2026/12/03", "1101"), name("2026/12/03", "1207")]

        assert pick_pair(names) == (names[0], names[1])

    def test_no_snapshot_near_an_hour_before(self):
        assert pick_pair([name("2026/12/03", "1037"), name("2026/12/03", "1207")]) is None

    def test_pair_can_cross_midnight(self):
        names = [name("2026/12/02", "2337"), name("2026/12/03", "0037")]

        assert pick_pair(names) == (names[0], names[1])

    def test_single_snapshot_or_none(self):
        assert pick_pair([LATEST]) is None
        assert pick_pair([]) is None

    def test_other_blobs_are_ignored(self):
        assert pick_pair(["raw/notes.txt", "dvcstore/files/md5/ab/cd", EARLIER, LATEST]) == (
            EARLIER,
            LATEST,
        )

    def test_impossible_times_are_ignored(self):
        assert snapshot_time("raw/2026/13/40/9999.json.gz") is None


class TestScore:
    def test_errors_are_measured_against_the_later_snapshot(self, store, model):
        result = score(model, store.snapshots[EARLIER], store.snapshots[LATEST])

        assert result.stations == 3
        assert result.model_version == "test-1"
        assert result.naive_mae == pytest.approx((2 + 0 + 3) / 3, abs=1e-4)
        assert result.mae >= 0
        assert result.predicted_at == "2026-12-03T11:07:30+00:00"
        assert result.observed_at == "2026-12-03T12:07:30+00:00"

    def test_stations_the_model_does_not_know_are_left_out(self, store, model):
        assert 7777 not in model.station_ids
        assert score(model, store.snapshots[EARLIER], store.snapshots[LATEST]).stations == 3

    def test_stations_out_of_service_are_left_out(self, model):
        earlier = snapshot("2026-12-03T11:07:30+00:00", {1001: 10, 1002: 4})
        latest = snapshot("2026-12-03T12:07:30+00:00", {1001: 8, 1002: 4}, is_renting=False)

        assert score(model, earlier, latest) is None

    def test_no_common_station_gives_no_result(self, model):
        earlier = snapshot("2026-12-03T11:07:30+00:00", {1001: 10})
        latest = snapshot("2026-12-03T12:07:30+00:00", {1002: 8})

        assert score(model, earlier, latest) is None

    def test_gain_over_naive(self, store, model):
        result = score(model, store.snapshots[EARLIER], store.snapshots[LATEST])

        expected = (result.naive_mae - result.mae) / result.naive_mae
        assert result.to_dict()["gain_over_naive"] == pytest.approx(expected, abs=1e-4)


class TestMonitor:
    def monitor(self, store, model, metrics=None):
        return AccuracyMonitor(store, lambda: model, metrics or Metrics(), 600, clock=lambda: NOW)

    def test_run_publishes_the_metrics(self, store, model):
        metrics = Metrics()

        result = self.monitor(store, model, metrics).run_once()

        value = metrics.registry.get_sample_value
        assert value("live_mae") == result.mae
        assert value("live_naive_mae") == result.naive_mae
        assert value("live_accuracy_stations") == 3
        observed = datetime(2026, 12, 3, 12, 7, 30, tzinfo=UTC).timestamp()
        assert value("live_accuracy_observed_timestamp_seconds") == observed

    def test_the_same_pair_is_not_downloaded_twice(self, store, model):
        monitor = self.monitor(store, model)
        monitor.run_once()
        monitor.run_once()

        assert store.reads == [EARLIER, LATEST]

    def test_a_new_snapshot_is_picked_up(self, store, model):
        monitor = self.monitor(store, model)
        monitor.run_once()
        store.snapshots[name("2026/12/03", "1222")] = snapshot(
            "2026-12-03T12:22:30+00:00", {1001: 3, 1002: 3, 1003: 3}
        )
        store.snapshots[name("2026/12/03", "1122")] = snapshot(
            "2026-12-03T11:22:30+00:00", {1001: 3, 1002: 3, 1003: 3}
        )

        result = monitor.run_once()

        assert result.observed_at == "2026-12-03T12:22:30+00:00"
        assert result.naive_mae == 0

    def test_store_failure_keeps_the_previous_result(self, store, model, capsys):
        monitor = self.monitor(store, model)
        first = monitor.run_once()
        store.fail = True

        assert monitor.run_once() is None
        assert monitor.latest is first
        assert monitor.last_error == "snapshot store answered HTTP 403"

    def test_no_model_means_no_result(self, store):
        monitor = AccuracyMonitor(store, lambda: None, Metrics(), 600, clock=lambda: NOW)

        assert monitor.run_once() is None
        assert monitor.last_error == "model not ready"

    def test_missing_pair_is_reported(self, model):
        store = FakeStore({LATEST: snapshot("2026-12-03T12:07:30+00:00", {1001: 8})})
        monitor = self.monitor(store, model)

        assert monitor.run_once() is None
        assert "60 minutes apart" in monitor.last_error


class TestEndpoint:
    def test_disabled_without_a_snapshot_store(self, client):
        assert client.get("/accuracy").json()["status"] == "disabled"

    def test_reports_the_latest_result(self, settings, test_model_dir, live, store):
        backend = LocalBackend(path=test_model_dir, name="velib-forecaster")
        app = create_app(settings, backend=backend, live=live, snapshots=store)
        with TestClient(app) as client:
            app.state.accuracy.run_once()
            body = client.get("/accuracy").json()
            metrics = client.get("/metrics").text

        assert body["status"] == "ok"
        assert body["model_version"] == "test-1"
        assert {"mae", "naive_mae", "gain_over_naive", "stations", "observed_at"} <= set(body)
        assert "live_mae " in metrics
        assert "live_naive_mae " in metrics


def test_storage_settings_enable_the_monitor(test_model_dir, monkeypatch):
    settings = Settings(
        _env_file=None,
        model_source="local",
        model_path=test_model_dir,
        azure_storage_account="account",
        azure_storage_container="container",
        azure_storage_sas_token="sig=secret-value",
    )

    assert "secret-value" not in repr(settings)
    assert (
        Settings(
            _env_file=None,
            model_source="local",
            model_path=test_model_dir,
            azure_storage_sas_token="",
        ).azure_storage_sas_token
        is None
    )


def test_store_errors_never_contain_the_token(monkeypatch):
    import requests

    def refuse(url, **kwargs):
        raise requests.ConnectionError(f"cannot reach {url}")

    monkeypatch.setattr(requests, "get", refuse)
    store = AzureSnapshots("account", "container", "sig=secret-value")

    with pytest.raises(RuntimeError) as error:
        store.names("raw/2026/12/03/")

    assert "secret-value" not in str(error.value)
    assert "ConnectionError" in str(error.value)
