"""Logs and metrics.

Logs are one JSON object per line on standard output. Metrics are exposed at /metrics for
Prometheus. Each app instance has its own metric registry, which keeps tests independent.
"""

from __future__ import annotations

import logging
import re
import threading
from collections import deque
from collections.abc import Mapping
from typing import Any

import structlog
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram

from ml.drift import compare

DRIFT_WINDOW = 500
DRIFT_EVERY = 100
_REQUEST_ID = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


def configure_logging(level: str) -> None:
    numeric = logging.getLevelName(level.upper())
    structlog.configure(
        processors=[
            structlog.contextvars.merge_contextvars,
            structlog.processors.add_log_level,
            structlog.processors.TimeStamper(fmt="iso", utc=True),
            structlog.processors.format_exc_info,
            structlog.processors.JSONRenderer(),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            numeric if isinstance(numeric, int) else logging.INFO
        ),
        logger_factory=structlog.PrintLoggerFactory(),
        cache_logger_on_first_use=False,
    )


def clean_request_id(value: str | None) -> str | None:
    """Accept a caller's request id only if it is short and plain. It ends up in every log line."""
    return value if value and _REQUEST_ID.match(value) else None


def trend(change: float) -> str:
    """The class of a prediction: will the station have fewer, about as many, or more bikes?"""
    if change <= -0.5:
        return "fewer"
    if change >= 0.5:
        return "more"
    return "same"


class Metrics:
    def __init__(self) -> None:
        self.registry = CollectorRegistry()
        self.requests = Counter(
            "http_requests_total",
            "HTTP requests handled",
            ["method", "path", "status"],
            registry=self.registry,
        )
        self.duration = Histogram(
            "http_request_duration_seconds",
            "Time to handle a request",
            ["path"],
            buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
            registry=self.registry,
        )
        self.predictions = Counter(
            "predictions_total",
            "Predictions served, by predicted trend and model version",
            ["prediction", "model_version"],
            registry=self.registry,
        )
        self.model_info = Gauge(
            "model_info",
            "Always 1. The label is the model version being served",
            ["model_version"],
            registry=self.registry,
        )
        self.feature_drift = Gauge(
            "feature_drift",
            "PSI of each feature over the last predictions against the champion's training data",
            ["feature"],
            registry=self.registry,
        )

        self.shadow_predictions = Counter(
            "shadow_predictions_total",
            "Requests also scored by the challenger. Its answer is never returned",
            ["champion_version", "challenger_version"],
            registry=self.registry,
        )
        self.shadow_difference = Histogram(
            "shadow_prediction_difference_bikes",
            "Absolute difference between the champion's and the challenger's prediction",
            buckets=(0.1, 0.25, 0.5, 1, 2, 3, 5, 10),
            registry=self.registry,
        )
        self.live_challenger_mae = Gauge(
            "live_challenger_mae",
            "Error of the challenger on the same live snapshots as live_mae, in bikes",
            registry=self.registry,
        )
        self.live_mae = Gauge(
            "live_mae",
            "Error of the serving model on the latest pair of live snapshots, in bikes",
            registry=self.registry,
        )
        self.live_naive_mae = Gauge(
            "live_naive_mae",
            "Error of the no-change forecast on the same stations, in bikes",
            registry=self.registry,
        )
        self.live_stations = Gauge(
            "live_accuracy_stations",
            "Stations compared in the latest live accuracy check",
            registry=self.registry,
        )
        self.live_observed = Gauge(
            "live_accuracy_observed_timestamp_seconds",
            "Time of the snapshot used as the truth in the latest live accuracy check",
            registry=self.registry,
        )

    def set_model(self, version: str) -> None:
        self.model_info.clear()
        self.model_info.labels(model_version=version).set(1)


class DriftMonitor:
    """Keeps the last predictions' features and recomputes drift every few predictions."""

    def __init__(self, metrics: Metrics, window: int = DRIFT_WINDOW, every: int = DRIFT_EVERY):
        self._metrics = metrics
        self._every = every
        self._rows: deque[Mapping[str, float]] = deque(maxlen=window)
        self._profile: Mapping[str, Any] | None = None
        self._since = 0
        self._lock = threading.Lock()
        self.latest: dict[str, float] = {}

    def reset(self, profile: Mapping[str, Any] | None) -> None:
        """Called when a model is loaded. The reference follows the model, also after a rollback."""
        with self._lock:
            self._profile = profile
            self._rows.clear()
            self._since = 0
            self.latest = {}
            self._metrics.feature_drift.clear()
            for name in (profile or {}).get("features", {}):
                self._metrics.feature_drift.labels(feature=name).set(0)

    def add(self, features: Mapping[str, float]) -> None:
        with self._lock:
            if self._profile is None or not features:
                return
            self._rows.append(features)
            self._since += 1
            if self._since < self._every:
                return
            self._since = 0
            self.latest = compare(self._profile, self._rows)
            for name, value in self.latest.items():
                self._metrics.feature_drift.labels(feature=name).set(value)
