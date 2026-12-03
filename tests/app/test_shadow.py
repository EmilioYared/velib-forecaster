"""Shadow mode: a challenger scores the same requests, and its answers are never returned."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.accuracy import AccuracyMonitor
from app.main import create_app
from app.model_loader import LoadedModel, LocalBackend
from app.observability import Metrics
from tests.app.conftest import KNOWN_STATION
from tests.app.test_accuracy import EARLIER, LATEST, NOW, FakeStore, snapshot

WHAT_IF = {"station_id": KNOWN_STATION, "bikes": 4, "docks": 16}


class Shifted:
    """A model that always answers two bikes more than the real one."""

    def __init__(self, pyfunc) -> None:
        self._pyfunc = pyfunc

    def predict(self, rows):
        return self._pyfunc.predict(rows) + 2

    def unwrap_python_model(self):
        return self._pyfunc.unwrap_python_model()


class Exploding:
    def predict(self, rows):
        raise RuntimeError("challenger is broken")


class ShadowBackend:
    def __init__(self, model_dir: Path, challenger: str | None = "shifted") -> None:
        self._backend = LocalBackend(path=model_dir, name="velib-forecaster")
        self.challenger = challenger
        self.champion_version = "2"

    def load(self) -> LoadedModel:
        return replace(self._backend.load(), version=self.champion_version)

    def load_challenger(self) -> LoadedModel | None:
        if self.challenger is None:
            return None
        base = self._backend.load()
        if self.challenger == "raises":
            raise RuntimeError("registry unreachable")
        if self.challenger == "same":
            return replace(base, version=self.champion_version)
        if self.challenger == "broken":
            return replace(base, version="1", _pyfunc=Exploding())
        return replace(base, version="1", _pyfunc=Shifted(base._pyfunc))


@pytest.fixture
def backend(test_model_dir: Path) -> ShadowBackend:
    return ShadowBackend(test_model_dir)


@pytest.fixture
def shadowed(settings, backend, live):
    with TestClient(create_app(settings, backend=backend, live=live)) as client:
        yield client


def metric(client: TestClient, name: str) -> list[str]:
    return [line for line in client.get("/metrics").text.splitlines() if line.startswith(name)]


def test_the_user_always_gets_the_champions_answer(shadowed, client):
    with_shadow = shadowed.post("/predict", json=WHAT_IF).json()
    without = client.post("/predict", json=WHAT_IF).json()

    assert with_shadow["predicted_bikes"] == without["predicted_bikes"]
    assert with_shadow["model"]["version"] == "2"
    assert "challenger" not in str(with_shadow)


def test_the_challenger_scores_the_same_request(shadowed):
    shadowed.post("/predict", json=WHAT_IF)
    shadowed.post("/predict", json=WHAT_IF)

    counted = metric(shadowed, "shadow_predictions_total{")

    assert counted == ['shadow_predictions_total{challenger_version="1",champion_version="2"} 2.0']
    assert metric(shadowed, "shadow_prediction_difference_bikes_count")[0].endswith(" 2.0")


def test_the_difference_is_measured(shadowed):
    shadowed.post("/predict", json=WHAT_IF)

    total = float(metric(shadowed, "shadow_prediction_difference_bikes_sum")[0].split()[-1])

    assert 0 < total <= 2.0


def test_the_log_line_carries_both_predictions(shadowed, capsys):
    import json

    capsys.readouterr()
    shadowed.post("/predict", json=WHAT_IF)
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines() if x.startswith("{")]

    line = next(item for item in lines if item["event"] == "prediction_made")

    assert line["model_version"] == "2"
    assert line["challenger_version"] == "1"
    assert line["challenger_predicted_bikes"] >= line["predicted_bikes"]


def test_model_info_names_the_challenger(shadowed, client):
    assert shadowed.get("/model-info").json()["challenger_version"] == "1"
    assert client.get("/model-info").json()["challenger_version"] is None


@pytest.mark.parametrize("kind", [None, "same", "raises", "broken"])
def test_no_usable_challenger_means_no_shadow_mode(settings, test_model_dir, live, kind):
    backend = ShadowBackend(test_model_dir, challenger=kind)
    with TestClient(create_app(settings, backend=backend, live=live)) as client:
        response = client.post("/predict", json=WHAT_IF)

        assert response.status_code == 200
        assert client.get("/ready").status_code == 200
        assert client.get("/model-info").json()["challenger_version"] is None
        assert metric(client, "shadow_predictions_total{") == []


def test_a_challenger_that_fails_later_never_breaks_a_prediction(settings, backend, live):
    app = create_app(settings, backend=backend, live=live)
    with TestClient(app) as client:
        state = app.state.model_state
        state.challenger = replace(state.challenger, _pyfunc=Exploding())

        response = client.post("/predict", json=WHAT_IF)

        assert response.status_code == 200
        assert response.json()["model"]["version"] == "2"


def test_reload_picks_up_a_new_challenger(settings, test_model_dir, live):
    backend = ShadowBackend(test_model_dir, challenger=None)
    app = create_app(settings, backend=backend, live=live)
    with TestClient(app):
        state = app.state.model_state
        assert state.challenger is None

        backend.challenger = "shifted"
        state.load()

        assert state.challenger.version == "1"


def test_live_accuracy_scores_both_on_the_same_snapshots(test_model_dir):
    backend = ShadowBackend(test_model_dir)
    champion, challenger = backend.load(), backend.load_challenger()
    store = FakeStore(
        {
            EARLIER: snapshot("2026-12-03T11:07:30+00:00", {1001: 10, 1002: 4, 1003: 16}),
            LATEST: snapshot("2026-12-03T12:07:30+00:00", {1001: 8, 1002: 4, 1003: 19}),
        }
    )
    metrics = Metrics()
    monitor = AccuracyMonitor(
        store,
        lambda: champion,
        metrics,
        600,
        clock=lambda: NOW,
        current_challenger=lambda: challenger,
    )

    result = monitor.run_once()

    assert monitor.challenger_latest.model_version == "1"
    assert monitor.challenger_latest.stations == result.stations
    assert monitor.challenger_latest.naive_mae == result.naive_mae
    assert monitor.challenger_latest.mae != result.mae
    assert metrics.registry.get_sample_value("live_challenger_mae") == monitor.challenger_latest.mae


def test_accuracy_endpoint_reports_the_challenger(settings, backend, live):
    store = FakeStore(
        {
            EARLIER: snapshot("2026-12-03T11:07:30+00:00", {1001: 10, 1002: 4}),
            LATEST: snapshot("2026-12-03T12:07:30+00:00", {1001: 8, 1002: 4}),
        }
    )
    app = create_app(settings, backend=backend, live=live, snapshots=store)
    with TestClient(app) as client:
        app.state.accuracy._clock = lambda: datetime(2026, 12, 3, 12, 20, tzinfo=UTC)
        app.state.accuracy.run_once()

        body = client.get("/accuracy").json()

    assert body["model_version"] == "2"
    assert body["challenger"]["version"] == "1"
    assert body["challenger"]["mae"] >= 0
