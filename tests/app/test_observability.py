"""Structured logs, request ids, metrics and drift."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from app.model_loader import LocalBackend
from app.observability import DriftMonitor, Metrics, clean_request_id, trend
from app.settings import Settings
from tests.app.conftest import KNOWN_STATION, UNKNOWN_STATION

WHAT_IF = {"station_id": KNOWN_STATION, "bikes": 4, "docks": 16}


def log_lines(capsys) -> list[dict]:
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    return [json.loads(line) for line in lines]


def metric(client: TestClient, name: str) -> list[str]:
    text = client.get("/metrics").text
    return [line for line in text.splitlines() if line.startswith(name)]


class TestRequestId:
    def test_request_id_is_created_when_missing(self, client):
        response = client.get("/health")

        assert len(response.headers["X-Request-ID"]) == 12

    def test_request_id_from_the_caller_is_kept(self, client):
        response = client.get("/health", headers={"X-Request-ID": "abc-123"})

        assert response.headers["X-Request-ID"] == "abc-123"

    @pytest.mark.parametrize("bad", ["", "a" * 65, "has space", 'quote"', "new\\nline", "<x>"])
    def test_unsafe_request_id_is_replaced(self, client, bad):
        response = client.get("/health", headers={"X-Request-ID": bad})

        assert response.headers["X-Request-ID"] != bad
        assert clean_request_id(bad) is None

    def test_every_log_line_of_a_request_carries_its_id(self, client, capsys):
        capsys.readouterr()
        client.post("/predict", json=WHAT_IF, headers={"X-Request-ID": "trace-me-1"})

        lines = log_lines(capsys)

        assert [line["event"] for line in lines] == ["prediction_made", "request"]
        assert {line["request_id"] for line in lines} == {"trace-me-1"}

    def test_request_ids_do_not_leak_between_requests(self, client, capsys):
        capsys.readouterr()
        client.post("/predict", json=WHAT_IF, headers={"X-Request-ID": "first"})
        client.get("/health", headers={"X-Request-ID": "second"})

        ids = [line["request_id"] for line in log_lines(capsys)]

        assert ids == ["first", "first", "second"]


class TestLogs:
    def test_startup_logs_the_model_version(self, settings, test_model_dir, live, capsys):
        capsys.readouterr()
        backend = LocalBackend(path=test_model_dir, name="velib-forecaster")
        with TestClient(create_app(settings, backend=backend, live=live)):
            pass

        loaded = [line for line in log_lines(capsys) if line["event"] == "model_loaded"]

        assert loaded[0]["model_version"] == "test-1"
        assert loaded[0]["level"] == "info"
        assert "timestamp" in loaded[0]

    def test_request_line_has_method_path_status_duration(self, client, capsys):
        capsys.readouterr()
        client.get("/model-info")

        line = log_lines(capsys)[-1]

        assert line["event"] == "request"
        assert (line["method"], line["path"], line["status"]) == ("GET", "/model-info", 200)
        assert line["duration_ms"] >= 0

    def test_prediction_line_describes_the_prediction(self, client, capsys):
        capsys.readouterr()
        client.post("/predict", json=WHAT_IF)

        line = next(item for item in log_lines(capsys) if item["event"] == "prediction_made")

        assert line["model_version"] == "test-1"
        assert line["prediction"] in {"fewer", "same", "more"}
        assert line["n_features"] == 8
        assert line["n_missing"] == 0
        assert line["latency_ms"] >= 0
        assert line["input_source"] == "request"

    def test_the_input_row_is_never_logged(self, client, capsys):
        capsys.readouterr()
        client.post("/predict", json={"station_id": KNOWN_STATION, "bikes": 37, "docks": 91})

        for line in log_lines(capsys):
            assert "bikes" not in line
            assert "docks" not in line
            assert 91 not in line.values()

    def test_client_error_is_a_warning(self, client, capsys):
        capsys.readouterr()
        client.post("/predict", json={"station_id": UNKNOWN_STATION, "bikes": 1, "docks": 1})

        line = log_lines(capsys)[-1]

        assert (line["status"], line["level"]) == (404, "warning")

    def test_unmatched_path_does_not_create_a_label_per_url(self, client, capsys):
        capsys.readouterr()
        client.get("/no/such/page/12345")

        assert log_lines(capsys)[-1]["path"] == "unmatched"

    def test_log_level_comes_from_the_settings(self, test_model_dir, live, capsys):
        settings = Settings(
            _env_file=None, model_source="local", model_path=test_model_dir, log_level="ERROR"
        )
        backend = LocalBackend(path=test_model_dir, name="velib-forecaster")
        capsys.readouterr()
        with TestClient(create_app(settings, backend=backend, live=live)) as quiet:
            quiet.post("/predict", json=WHAT_IF)

        assert log_lines(capsys) == []


@pytest.fixture
def faulty(test_model_dir: Path, live):
    settings = Settings(
        _env_file=None, model_source="local", model_path=test_model_dir, fault_injection=True
    )
    backend = LocalBackend(path=test_model_dir, name="velib-forecaster")
    app = create_app(settings, backend=backend, live=live)
    with TestClient(app, raise_server_exceptions=False) as client:
        yield client


class TestFailures:
    def test_failed_request_is_a_500_logged_at_error_level(self, faulty, capsys):
        capsys.readouterr()
        response = faulty.post(
            "/predict", json=WHAT_IF, headers={"X-Simulate-Failure": "1", "X-Request-ID": "boom-1"}
        )

        assert response.status_code == 500
        assert response.json() == {"detail": "internal error", "request_id": "boom-1"}
        assert response.headers["X-Request-ID"] == "boom-1"
        lines = log_lines(capsys)
        assert [line["event"] for line in lines] == ["unhandled_error", "request"]
        assert {line["level"] for line in lines} == {"error"}
        assert "simulated failure" in lines[0]["exception"]
        assert lines[1]["status"] == 500

    def test_failure_is_counted_as_a_5xx(self, faulty):
        faulty.post("/predict", json=WHAT_IF, headers={"X-Simulate-Failure": "1"})

        assert metric(faulty, 'http_requests_total{method="POST",path="/predict",status="500"}')

    def test_fault_injection_is_off_by_default(self, client):
        response = client.post("/predict", json=WHAT_IF, headers={"X-Simulate-Failure": "1"})

        assert response.status_code == 200


class TestMetrics:
    def test_all_five_metrics_are_exposed(self, client):
        client.post("/predict", json=WHAT_IF)

        text = client.get("/metrics").text

        for name in (
            "http_requests_total",
            "http_request_duration_seconds",
            "predictions_total",
            "model_info",
            "feature_drift",
        ):
            assert f"# TYPE {name}" in text

    def test_requests_are_counted_by_method_path_and_status(self, client):
        client.post("/predict", json=WHAT_IF)
        client.post("/predict", json=WHAT_IF)
        client.post("/predict", json={"station_id": UNKNOWN_STATION, "bikes": 1, "docks": 1})

        ok = metric(client, 'http_requests_total{method="POST",path="/predict",status="200"}')
        missing = metric(client, 'http_requests_total{method="POST",path="/predict",status="404"}')

        assert ok[0].endswith(" 2.0")
        assert missing[0].endswith(" 1.0")

    def test_predictions_are_counted_by_trend_and_version(self, client):
        client.post("/predict", json=WHAT_IF)

        lines = metric(client, "predictions_total{")

        assert len(lines) == 1
        assert 'model_version="test-1"' in lines[0]

    def test_model_info_shows_the_version_served(self, client):
        assert metric(client, "model_info{") == ['model_info{model_version="test-1"} 1.0']

    def test_drift_has_a_value_for_each_monitored_feature(self, client):
        features = {line.split('"')[1] for line in metric(client, "feature_drift{")}

        assert features == {"bikes", "docks", "capacity", "fill", "st_fill", "st_flow"}

    def test_duration_histogram_is_labelled_by_path(self, client):
        client.post("/predict", json=WHAT_IF)

        assert metric(client, 'http_request_duration_seconds_count{path="/predict"}')


class TestWhatIfTime:
    def test_a_what_if_can_be_asked_for_another_time(self, client):
        body = client.post("/predict", json={**WHAT_IF, "ts": "2026-10-12T08:00:00+02:00"}).json()

        assert body["predicted_for"] == "2026-10-12T07:00:00Z"

    @pytest.mark.parametrize(
        "payload",
        [
            {**WHAT_IF, "ts": "2026-10-12T08:00:00"},
            {**WHAT_IF, "ts": "next monday"},
            {**WHAT_IF, "ts": 12},
            {"station_id": KNOWN_STATION, "ts": "2026-10-12T08:00:00+02:00"},
        ],
    )
    def test_invalid_time_is_rejected(self, client, payload):
        assert client.post("/predict", json=payload).status_code == 422


class TestDriftMonitor:
    PROFILE = {
        "features": {
            "bikes": {"edges": [5.0, 10.0], "shares": [0.3, 0.4, 0.3], "missing": 0.0},
        }
    }

    def gauge(self, metrics: Metrics) -> float:
        return metrics.registry.get_sample_value("feature_drift", {"feature": "bikes"})

    def test_drift_is_recomputed_every_n_predictions(self):
        metrics = Metrics()
        monitor = DriftMonitor(metrics, window=50, every=10)
        monitor.reset(self.PROFILE)
        for _ in range(9):
            monitor.add({"bikes": 40.0})
        assert self.gauge(metrics) == 0

        monitor.add({"bikes": 40.0})

        assert self.gauge(metrics) > 0.2

    def test_traffic_like_training_has_low_drift(self):
        metrics = Metrics()
        monitor = DriftMonitor(metrics, window=100, every=100)
        monitor.reset(self.PROFILE)
        for value in [2.0] * 30 + [7.0] * 40 + [12.0] * 30:
            monitor.add({"bikes": value})

        assert self.gauge(metrics) < 0.01

    def test_old_predictions_leave_the_window(self):
        metrics = Metrics()
        monitor = DriftMonitor(metrics, window=100, every=100)
        monitor.reset(self.PROFILE)
        for _ in range(100):
            monitor.add({"bikes": 40.0})
        shifted = self.gauge(metrics)
        for value in [2.0] * 30 + [7.0] * 40 + [12.0] * 30:
            monitor.add({"bikes": value})

        assert shifted > 0.2
        assert self.gauge(metrics) < 0.01

    def test_loading_a_model_resets_the_window_and_the_reference(self):
        metrics = Metrics()
        monitor = DriftMonitor(metrics, window=10, every=10)
        monitor.reset(self.PROFILE)
        for _ in range(10):
            monitor.add({"bikes": 40.0})
        assert self.gauge(metrics) > 0.2

        monitor.reset(self.PROFILE)

        assert self.gauge(metrics) == 0
        assert monitor.latest == {}

    def test_no_profile_means_no_drift_metric(self):
        metrics = Metrics()
        monitor = DriftMonitor(metrics, window=10, every=1)
        monitor.reset(None)
        monitor.add({"bikes": 40.0})

        assert self.gauge(metrics) is None


@pytest.mark.parametrize(
    ("change", "expected"),
    [
        (-3.0, "fewer"),
        (-0.5, "fewer"),
        (-0.49, "same"),
        (0.0, "same"),
        (0.49, "same"),
        (0.5, "more"),
    ],
)
def test_trend_buckets(change, expected):
    assert trend(change) == expected
