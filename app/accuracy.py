"""Live accuracy: is the serving model still right about the real world?

The truth for a 60-minute forecast arrives 60 minutes later. The collector stores a snapshot of
every station every 15 minutes, so the app can take the snapshot from an hour ago, ask the
serving model what it would have predicted for every station, and compare with the latest
snapshot. That gives the model's error on live data, next to the error of the naive "no change"
forecast on the same stations, without waiting for users to send requests.
"""

from __future__ import annotations

import gzip
import json
import re
import threading
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

import numpy as np
import pandas as pd
import requests
import structlog

from app.model_loader import LoadedModel
from app.observability import Metrics

log = structlog.get_logger("velib.accuracy")

HORIZON = timedelta(minutes=60)
TOLERANCE = timedelta(minutes=8)
TIMEOUT_SECONDS = 30
_NAME = re.compile(r"raw/(\d{4})/(\d{2})/(\d{2})/(\d{2})(\d{2})\.json\.gz$")


class SnapshotStore(Protocol):
    def names(self, prefix: str) -> list[str]: ...

    def read(self, name: str) -> dict[str, Any]: ...


@dataclass(frozen=True)
class AzureSnapshots:
    """Read-only access to the collector's snapshots with a container SAS token."""

    account: str
    container: str
    sas_token: str

    @property
    def _base(self) -> str:
        return f"https://{self.account}.blob.core.windows.net/{self.container}"

    def _get(self, url: str, **kwargs: Any) -> requests.Response:
        try:
            response = requests.get(url, timeout=TIMEOUT_SECONDS, **kwargs)
        except requests.RequestException as exc:
            # The URL carries the SAS token, so it must never reach a log line.
            raise RuntimeError(f"snapshot store unreachable: {type(exc).__name__}") from None
        if not response.ok:
            raise RuntimeError(f"snapshot store answered HTTP {response.status_code}")
        return response

    def names(self, prefix: str) -> list[str]:
        token = self.sas_token.lstrip("?")
        response = self._get(
            f"{self._base}?restype=container&comp=list&{token}", params={"prefix": prefix}
        )
        return [node.text or "" for node in ET.fromstring(response.content).iter("Name")]

    def read(self, name: str) -> dict[str, Any]:
        response = self._get(f"{self._base}/{name}?{self.sas_token.lstrip('?')}")
        loaded: dict[str, Any] = json.loads(gzip.decompress(response.content))
        return loaded


def snapshot_time(name: str) -> datetime | None:
    match = _NAME.search(name)
    if not match:
        return None
    year, month, day, hour, minute = (int(part) for part in match.groups())
    try:
        return datetime(year, month, day, hour, minute, tzinfo=UTC)
    except ValueError:
        return None


def pick_pair(names: list[str]) -> tuple[str, str] | None:
    """The latest snapshot and the one taken closest to 60 minutes before it, or None."""
    timed = sorted((when, name) for name in names if (when := snapshot_time(name)) is not None)
    if not timed:
        return None
    latest_time, latest_name = timed[-1]
    wanted = latest_time - HORIZON
    gap, earlier_name = min((abs(when - wanted), name) for when, name in timed)
    return (earlier_name, latest_name) if gap <= TOLERANCE else None


def _usable(snapshot: dict[str, Any]) -> pd.DataFrame:
    frame = pd.DataFrame(snapshot.get("stations", []))
    if frame.empty:
        return pd.DataFrame(columns=["station_id", "bikes", "docks"])
    frame = frame[frame["is_installed"].astype(bool) & frame["is_renting"].astype(bool)]
    frame = frame.assign(bikes=frame["mechanical"] + frame["ebike"])
    frame = frame[frame["bikes"] + frame["docks"] > 0]
    return frame[["station_id", "bikes", "docks"]].drop_duplicates("station_id")


@dataclass(frozen=True)
class Accuracy:
    model_version: str
    predicted_at: str
    observed_at: str
    stations: int
    mae: float
    naive_mae: float

    @property
    def gain_over_naive(self) -> float:
        return (self.naive_mae - self.mae) / self.naive_mae if self.naive_mae else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "gain_over_naive": round(self.gain_over_naive, 4)}


def score(model: LoadedModel, earlier: dict[str, Any], latest: dict[str, Any]) -> Accuracy | None:
    """Predict from the earlier snapshot and compare with what the latest one shows."""
    then = _usable(earlier)
    now = _usable(latest).rename(columns={"bikes": "actual"})[["station_id", "actual"]]
    rows = then.merge(now, on="station_id")
    rows = rows[rows["station_id"].isin(model.station_ids)]
    if rows.empty:
        return None
    rows = rows.assign(ts=pd.Timestamp(earlier["fetched_at"]))
    predicted = model.predict_many(rows[["station_id", "bikes", "docks", "ts"]])
    actual = rows["actual"].to_numpy()
    return Accuracy(
        model_version=model.version,
        predicted_at=str(earlier["fetched_at"]),
        observed_at=str(latest["fetched_at"]),
        stations=len(rows),
        mae=round(float(np.abs(predicted - actual).mean()), 4),
        naive_mae=round(float(np.abs(rows["bikes"].to_numpy() - actual).mean()), 4),
    )


class AccuracyMonitor:
    """Recomputes live accuracy on a timer and publishes it as metrics."""

    def __init__(
        self,
        store: SnapshotStore,
        current_model: Callable[[], LoadedModel | None],
        metrics: Metrics,
        interval_seconds: float,
        clock: Callable[[], datetime] = lambda: datetime.now(UTC),
        current_challenger: Callable[[], LoadedModel | None] = lambda: None,
    ) -> None:
        self._store = store
        self._current_model = current_model
        self._current_challenger = current_challenger
        self.challenger_latest: Accuracy | None = None
        self._metrics = metrics
        self._interval = interval_seconds
        self._clock = clock
        self._stop = threading.Event()
        self._last_name: str | None = None
        self.latest: Accuracy | None = None
        self.last_error: str | None = "not computed yet"

    def run_once(self) -> Accuracy | None:
        model = self._current_model()
        if model is None:
            self.last_error = "model not ready"
            return None
        try:
            now = self._clock()
            names: list[str] = []
            for day in (now - timedelta(days=1), now):
                names += self._store.names(day.strftime("raw/%Y/%m/%d/"))
            pair = pick_pair(names)
            if pair is None:
                self.last_error = "no pair of snapshots 60 minutes apart"
                log.warning("live_accuracy_unavailable", reason=self.last_error)
                return None
            challenger = self._current_challenger()
            shadow_version = (
                self.challenger_latest.model_version if self.challenger_latest else None
            )
            same_models = (
                self.latest is not None
                and self.latest.model_version == model.version
                and shadow_version == (challenger.version if challenger else None)
            )
            if pair[1] == self._last_name and same_models:
                return self.latest
            earlier, latest = self._store.read(pair[0]), self._store.read(pair[1])
            result = score(model, earlier, latest)
            # The challenger is scored on exactly the same snapshots as the champion.
            shadow = score(challenger, earlier, latest) if challenger else None
        except Exception as exc:
            self.last_error = str(exc)
            log.error("live_accuracy_failed", reason=self.last_error)
            return None
        if result is None:
            self.last_error = "no station common to both snapshots and the model"
            return None
        self._last_name = pair[1]
        self.latest, self.last_error = result, None
        self._metrics.live_mae.set(result.mae)
        self._metrics.live_naive_mae.set(result.naive_mae)
        self._metrics.live_stations.set(result.stations)
        observed = datetime.fromisoformat(result.observed_at)
        self._metrics.live_observed.set(observed.timestamp())
        self.challenger_latest = shadow
        if shadow is not None:
            self._metrics.live_challenger_mae.set(shadow.mae)
        else:
            self._metrics.live_challenger_mae.set(float("nan"))
        log.info(
            "live_accuracy",
            **result.to_dict(),
            challenger_version=shadow.model_version if shadow else None,
            challenger_mae=shadow.mae if shadow else None,
        )
        return result

    def start(self) -> None:
        def loop() -> None:
            while True:
                self.run_once()
                if self._stop.wait(self._interval):
                    return

        threading.Thread(target=loop, name="live-accuracy", daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
