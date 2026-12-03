from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.live import LiveFeedError, StationInfo, StationState
from app.main import create_app
from app.model_loader import LocalBackend
from app.settings import Settings

KNOWN_STATION = 1001
UNKNOWN_STATION = 999_999


class FakeLive:
    """Stands in for the live feed so tests never use the network."""

    def __init__(self) -> None:
        self.states: dict[int, StationState] = {KNOWN_STATION: StationState(bikes=7, docks=13)}
        self.down = False

    def catalog(self) -> list[StationInfo]:
        if self.down:
            raise LiveFeedError("cannot fetch the live feed: ConnectionError")
        return [
            StationInfo(KNOWN_STATION, "Bastille - Test", 48.853, 2.369, 20),
            StationInfo(1002, "Gare de Lyon - Test", 48.844, 2.374, 25),
            StationInfo(UNKNOWN_STATION, "Not in the model", 48.86, 2.35, 30),
        ]

    def station(self, station_id: int) -> StationState | None:
        if self.down:
            raise LiveFeedError("cannot fetch the live feed: ConnectionError")
        return self.states.get(station_id)


@pytest.fixture
def settings(test_model_dir: Path) -> Settings:
    return Settings(
        _env_file=None, model_source="local", model_path=test_model_dir, model_retry_seconds=0.05
    )


@pytest.fixture
def live() -> FakeLive:
    return FakeLive()


@pytest.fixture
def client(settings: Settings, test_model_dir: Path, live: FakeLive) -> Iterator[TestClient]:
    backend = LocalBackend(path=test_model_dir, name=settings.model_name)
    with TestClient(create_app(settings, backend=backend, live=live)) as test_client:
        yield test_client
