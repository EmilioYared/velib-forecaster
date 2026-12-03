"""Current state of the stations, read from the live Vélib' feed with a short cache."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any

import requests

TIMEOUT_SECONDS = 10


class LiveFeedError(RuntimeError):
    """The live feed is unreachable or unusable."""


@dataclass(frozen=True)
class StationState:
    bikes: int
    docks: int


@dataclass(frozen=True)
class StationInfo:
    station_id: int
    name: str
    lat: float
    lon: float
    capacity: int


CATALOG_CACHE_SECONDS = 6 * 3600


def parse_status(feed: Any) -> dict[int, StationState]:
    try:
        stations = feed["data"]["stations"]
    except (KeyError, TypeError) as exc:
        raise LiveFeedError("unexpected feed shape") from exc
    states: dict[int, StationState] = {}
    for station in stations:
        try:
            bikes, docks = station["num_bikes_available"], station["num_docks_available"]
            if min(bikes, docks) < 0:
                continue
            states[int(station["station_id"])] = StationState(int(bikes), int(docks))
        except (KeyError, TypeError, ValueError):
            continue
    if not states:
        raise LiveFeedError("the feed has no usable station")
    return states


def parse_information(feed: Any) -> list[StationInfo]:
    """Name, position and size of each station. Malformed entries are skipped."""
    try:
        stations = feed["data"]["stations"]
    except (KeyError, TypeError) as exc:
        raise LiveFeedError("unexpected feed shape") from exc
    catalog = []
    for station in stations:
        try:
            catalog.append(
                StationInfo(
                    station_id=int(station["station_id"]),
                    name=str(station["name"]),
                    lat=float(station["lat"]),
                    lon=float(station["lon"]),
                    capacity=int(station["capacity"]),
                )
            )
        except (KeyError, TypeError, ValueError):
            continue
    if not catalog:
        raise LiveFeedError("the feed has no usable station")
    return catalog


class LiveFeed:
    def __init__(self, base_url: str, cache_seconds: float) -> None:
        self._url = f"{base_url.rstrip('/')}/station_status.json"
        self._cache_seconds = cache_seconds
        self._lock = threading.Lock()
        self._states: dict[int, StationState] = {}
        self._fetched_at = float("-inf")
        self._information_url = f"{base_url.rstrip('/')}/station_information.json"
        self._catalog: list[StationInfo] = []
        self._catalog_at = float("-inf")

    def _download(self, url: str | None = None) -> Any:
        try:
            response = requests.get(url or self._url, timeout=TIMEOUT_SECONDS)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            raise LiveFeedError(f"cannot fetch the live feed: {type(exc).__name__}") from exc

    def catalog(self) -> list[StationInfo]:
        """All stations with their name and position. Changes rarely, so cached for hours."""
        with self._lock:
            if time.monotonic() - self._catalog_at > CATALOG_CACHE_SECONDS:
                self._catalog = parse_information(self._download(self._information_url))
                self._catalog_at = time.monotonic()
            return self._catalog

    def station(self, station_id: int) -> StationState | None:
        """Current state of one station, or None when the feed does not list it."""
        with self._lock:
            if time.monotonic() - self._fetched_at > self._cache_seconds:
                self._states = parse_status(self._download())
                self._fetched_at = time.monotonic()
            return self._states.get(station_id)
