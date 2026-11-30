"""Parse and validate the Vélib' GBFS feeds.

Pure functions only: no network and no storage, so every rule can be unit tested with fixtures.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

MIN_STATIONS = 1000
MAX_REJECTED_SHARE = 0.05
MAX_FEED_AGE_SECONDS = 3600


class FeedError(ValueError):
    """The feed cannot be trusted. Nothing must be uploaded."""


@dataclass(frozen=True)
class StationRow:
    station_id: int
    station_code: str
    mechanical: int
    ebike: int
    docks: int
    capacity: int
    is_installed: bool
    is_renting: bool
    is_returning: bool
    last_reported: int


@dataclass(frozen=True)
class Snapshot:
    fetched_at: datetime
    feed_updated_at: int
    stations: list[StationRow]
    rejected: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "fetched_at": self.fetched_at.isoformat(),
            "feed_updated_at": self.feed_updated_at,
            "rejected": self.rejected,
            "stations": [asdict(row) for row in self.stations],
        }


def _stations(feed: Any, name: str) -> list[Any]:
    try:
        stations = feed["data"]["stations"]
    except (KeyError, TypeError) as exc:
        raise FeedError(f"{name}: missing data.stations") from exc
    if not isinstance(stations, list):
        raise FeedError(f"{name}: data.stations is not a list")
    return stations


def _count(value: Any) -> int:
    """A count must be a non-negative integer. Booleans are not counts."""
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"not a non-negative integer: {value!r}")
    return value


def _bike_types(raw: Any) -> tuple[int, int]:
    """The feed gives bike types as a list of one-key objects: [{"mechanical": 3}, {"ebike": 1}]."""
    if not isinstance(raw, list):
        raise ValueError("num_bikes_available_types is not a list")
    merged: dict[str, Any] = {}
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("bike type entry is not an object")
        merged.update(item)
    return _count(merged["mechanical"]), _count(merged["ebike"])


def _row(status: dict[str, Any], capacities: dict[int, Any]) -> StationRow:
    station_id = status["station_id"]
    if isinstance(station_id, bool) or not isinstance(station_id, int):
        raise ValueError("station_id is not an integer")
    mechanical, ebike = _bike_types(status["num_bikes_available_types"])
    return StationRow(
        station_id=station_id,
        station_code=str(status["stationCode"]),
        mechanical=mechanical,
        ebike=ebike,
        docks=_count(status["num_docks_available"]),
        capacity=_count(capacities[station_id]),
        is_installed=bool(status["is_installed"]),
        is_renting=bool(status["is_renting"]),
        is_returning=bool(status["is_returning"]),
        last_reported=_count(status["last_reported"]),
    )


def build_snapshot(
    status_feed: Any,
    information_feed: Any,
    fetched_at: datetime,
    *,
    min_stations: int = MIN_STATIONS,
    max_rejected_share: float = MAX_REJECTED_SHARE,
    max_feed_age_seconds: int = MAX_FEED_AGE_SECONDS,
) -> Snapshot:
    """Turn the two raw feeds into one validated snapshot, or raise FeedError.

    A single malformed station is dropped and counted. The whole feed is refused when it is
    stale, too small, or when too many stations are malformed.
    """
    if fetched_at.tzinfo is None:
        raise ValueError("fetched_at must be timezone-aware")

    statuses = _stations(status_feed, "station_status")
    information = _stations(information_feed, "station_information")

    updated_at = status_feed.get("lastUpdatedOther")
    if isinstance(updated_at, bool) or not isinstance(updated_at, int):
        raise FeedError("station_status: missing lastUpdatedOther")
    age = fetched_at.timestamp() - updated_at
    if age > max_feed_age_seconds:
        raise FeedError(f"station_status: feed is stale ({age:.0f}s old)")

    capacities: dict[int, Any] = {}
    for item in information:
        if isinstance(item, dict) and isinstance(item.get("station_id"), int):
            capacities[item["station_id"]] = item.get("capacity")

    rows: list[StationRow] = []
    rejected = 0
    seen: set[int] = set()
    for status in statuses:
        try:
            row = _row(status, capacities)
        except (KeyError, TypeError, ValueError):
            rejected += 1
            continue
        if row.station_id in seen:
            rejected += 1
            continue
        seen.add(row.station_id)
        rows.append(row)

    if len(rows) < min_stations:
        raise FeedError(f"only {len(rows)} valid stations, expected at least {min_stations}")
    if rejected > max_rejected_share * len(statuses):
        raise FeedError(f"{rejected} of {len(statuses)} stations are malformed")

    return Snapshot(
        fetched_at=fetched_at.astimezone(UTC),
        feed_updated_at=updated_at,
        stations=rows,
        rejected=rejected,
    )
