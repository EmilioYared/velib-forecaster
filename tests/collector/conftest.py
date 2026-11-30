from __future__ import annotations

import copy
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

FIXTURES = Path(__file__).parent.parent / "fixtures"


def _load(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


@pytest.fixture
def status_feed() -> Any:
    """Five real stations saved from the live station_status feed."""
    return _load("station_status.json")


@pytest.fixture
def information_feed() -> Any:
    return _load("station_information.json")


@pytest.fixture
def fetched_at(status_feed: Any) -> datetime:
    """One minute after the feed was generated, so the fixture is never stale."""
    return datetime.fromtimestamp(status_feed["lastUpdatedOther"] + 60, tz=UTC)


@pytest.fixture
def make_feeds(status_feed: Any, information_feed: Any):
    """Build feeds of any size by repeating the first real station with new ids."""

    def build(count: int) -> tuple[Any, Any]:
        status, information = copy.deepcopy(status_feed), copy.deepcopy(information_feed)
        status_template = status["data"]["stations"][0]
        information_template = information["data"]["stations"][0]
        status["data"]["stations"] = [{**status_template, "station_id": i} for i in range(count)]
        information["data"]["stations"] = [
            {**information_template, "station_id": i} for i in range(count)
        ]
        return status, information

    return build
