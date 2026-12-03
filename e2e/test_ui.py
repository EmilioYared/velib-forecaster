"""End-to-end tests of the web page in a real browser, against a running service.

    export E2E_BASE_URL=http://localhost:8000 E2E_MODEL_VERSION=2
    pytest -c e2e/pytest.ini e2e --browser chromium

They drive the page the way a visitor does: search a station, ask for a forecast, read the
answer. The map is an enhancement and is not required for any of them.
"""

from __future__ import annotations

import os
import re

import pytest
from playwright.sync_api import Page, expect

BASE_URL = os.environ.get("E2E_BASE_URL", "http://localhost:8000").rstrip("/")
MODEL_VERSION = os.environ.get("E2E_MODEL_VERSION")
STATION = os.environ.get("E2E_STATION_QUERY", "Bastille")


@pytest.fixture
def home(page: Page) -> Page:
    page.goto(BASE_URL + "/")
    expect(page.get_by_test_id("catalog-status")).to_contain_text("stations known to the model")
    return page


def choose_station(page: Page) -> str:
    page.get_by_test_id("search").fill(STATION)
    first = page.get_by_test_id("results").get_by_role("option").first
    expect(first).to_be_visible()
    name = first.locator("span").inner_text()
    first.click()
    expect(page.get_by_test_id("station-name")).to_have_text(name)
    return name


def what_if(page: Page, bikes: str, docks: str) -> None:
    page.get_by_text("What if the station looked different?").click()
    page.get_by_test_id("bikes").fill(bikes)
    page.get_by_test_id("docks").fill(docks)
    page.get_by_test_id("predict-whatif").click()


def test_page_shows_the_model_version_that_is_serving(home: Page):
    badge = home.get_by_test_id("model-badge")

    expect(badge).to_contain_text(re.compile(r"version \S+"))
    if MODEL_VERSION:
        expect(badge).to_contain_text(f"version {MODEL_VERSION}")


def test_search_filters_stations_by_name(home: Page):
    home.get_by_test_id("search").fill(STATION)

    options = home.get_by_test_id("results").get_by_role("option")

    expect(options.first).to_contain_text(re.compile(STATION, re.IGNORECASE))
    assert 1 <= options.count() <= 30


def test_search_with_no_match_shows_nothing(home: Page):
    home.get_by_test_id("search").fill("zzzz no such station")

    expect(home.get_by_test_id("results").get_by_role("option")).to_have_count(0)


def test_what_if_forecast_shows_the_answer_and_the_model(home: Page):
    choose_station(home)
    what_if(home, "5", "15")

    result = home.get_by_test_id("result")

    expect(result).to_contain_text("bikes in 60 minutes")
    expect(result).to_contain_text("Now: 5 bikes of 20 (your what-if)")
    expect(result).to_contain_text(re.compile(r"Answered by model version \S+"))
    predicted = float(home.get_by_test_id("predicted").inner_text().split()[0])
    assert 0 <= predicted <= 20
    if MODEL_VERSION:
        expect(result).to_contain_text(f"model version {MODEL_VERSION}")


def test_invalid_what_if_is_explained_not_hidden(home: Page):
    choose_station(home)
    what_if(home, "500", "15")

    result = home.get_by_test_id("result")

    expect(result).to_contain_text("The request was refused")
    expect(result).to_have_class(re.compile("error"))


def test_forecast_from_the_live_state(home: Page):
    choose_station(home)
    home.get_by_test_id("predict-live").click()

    result = home.get_by_test_id("result")

    # A station can be out of service at any moment, so both honest answers are accepted.
    expect(result).to_contain_text(re.compile("bikes in 60 minutes|not reporting right now"))


def test_live_check_panel_says_something_definite(home: Page):
    panel = home.get_by_test_id("accuracy")

    expect(panel).not_to_have_text("Loading…")
    expect(panel).to_contain_text(re.compile("Average error in bikes|not configured|No live check"))


def test_choosing_another_station_clears_the_previous_answer(home: Page):
    choose_station(home)
    what_if(home, "5", "15")
    expect(home.get_by_test_id("result")).to_be_visible()

    home.get_by_test_id("search").fill("Gare")
    home.get_by_test_id("results").get_by_role("option").first.click()

    expect(home.get_by_test_id("result")).to_be_hidden()
