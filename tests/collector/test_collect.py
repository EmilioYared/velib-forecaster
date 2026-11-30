from __future__ import annotations

import gzip
import json
from datetime import UTC, datetime, timedelta, timezone

import pytest
import requests

from collector import collect as collect_module
from collector.collect import blob_name, collect, encode, feed_session, main
from collector.feed import FeedError, build_snapshot
from collector.storage import StorageError


class FakeUploader:
    def __init__(self) -> None:
        self.uploads: list[tuple[str, bytes, str]] = []

    def upload(self, name: str, data: bytes, content_type: str) -> None:
        self.uploads.append((name, data, content_type))


def fetcher(status, information):
    def fetch(url: str):
        return status if url.endswith("station_status.json") else information

    return fetch


@pytest.fixture
def storage_env(monkeypatch):
    monkeypatch.setenv("AZURE_STORAGE_ACCOUNT", "account")
    monkeypatch.setenv("AZURE_STORAGE_CONTAINER", "container")
    monkeypatch.setenv("AZURE_STORAGE_SAS_TOKEN", "sig=secret-value")


class TestBlobName:
    def test_path_is_built_from_the_utc_time(self):
        assert blob_name(datetime(2026, 12, 1, 9, 5, tzinfo=UTC)) == "raw/2026/12/01/0905.json.gz"

    def test_other_timezones_are_converted_to_utc(self):
        paris = timezone(timedelta(hours=1))

        local = datetime(2026, 12, 1, 0, 30, tzinfo=paris)

        assert blob_name(local) == "raw/2026/11/30/2330.json.gz"


class TestFeedSession:
    def test_transient_errors_are_retried_with_backoff(self):
        retry = feed_session().get_adapter("https://example.org").max_retries

        assert retry.total == 3
        assert retry.backoff_factor == 2
        assert {502, 503, 504} <= set(retry.status_forcelist)

    def test_only_reads_are_retried(self):
        retry = feed_session().get_adapter("https://example.org").max_retries

        assert set(retry.allowed_methods) == {"GET"}


class TestCollect:
    def test_valid_feed_is_uploaded_once(self, make_feeds, fetched_at):
        status, information = make_feeds(1200)
        uploader = FakeUploader()

        name, snapshot = collect(fetcher(status, information), uploader, fetched_at)

        assert len(uploader.uploads) == 1
        uploaded_name, data, content_type = uploader.uploads[0]
        assert uploaded_name == name == blob_name(fetched_at)
        assert content_type == "application/gzip"
        stored = json.loads(gzip.decompress(data))
        assert len(stored["stations"]) == len(snapshot.stations) == 1200

    def test_rejected_feed_uploads_nothing(self, make_feeds, fetched_at):
        status, information = make_feeds(10)
        uploader = FakeUploader()

        with pytest.raises(FeedError):
            collect(fetcher(status, information), uploader, fetched_at)

        assert uploader.uploads == []

    def test_encoding_is_deterministic(self, status_feed, information_feed, fetched_at):
        snapshot = build_snapshot(status_feed, information_feed, fetched_at, min_stations=1)

        assert encode(snapshot) == encode(snapshot)


class TestMain:
    def test_missing_settings_exit_with_code_2(self, monkeypatch, capsys):
        for name in ("AZURE_STORAGE_ACCOUNT", "AZURE_STORAGE_CONTAINER", "AZURE_STORAGE_SAS_TOKEN"):
            monkeypatch.delenv(name, raising=False)

        assert main() == 2
        assert "AZURE_STORAGE_SAS_TOKEN" in capsys.readouterr().err

    def test_broken_feed_exits_non_zero(self, monkeypatch, storage_env, capsys):
        monkeypatch.setattr(collect_module, "fetch_json", lambda url: {"data": {"stations": []}})

        assert main() == 1
        assert "nothing uploaded" in capsys.readouterr().err

    def test_network_failure_exits_non_zero(self, monkeypatch, storage_env, capsys):
        def fail(url: str):
            raise requests.ConnectionError("unreachable")

        monkeypatch.setattr(collect_module, "fetch_json", fail)

        assert main() == 1
        assert "could not fetch the feed" in capsys.readouterr().err

    def test_storage_failure_does_not_print_the_token(
        self, monkeypatch, storage_env, make_feeds, capsys
    ):
        status, information = make_feeds(1200)
        status["lastUpdatedOther"] = int(datetime.now(UTC).timestamp())
        monkeypatch.setattr(collect_module, "fetch_json", fetcher(status, information))

        def refuse(method, url, **kwargs):
            raise requests.ConnectionError(f"cannot reach {url}")

        monkeypatch.setattr(requests, "request", refuse)

        assert main() == 1
        captured = capsys.readouterr()
        assert "storage error" in captured.err
        assert "secret-value" not in captured.err + captured.out


def test_storage_error_hides_the_url(monkeypatch, storage_env):
    from collector.storage import BlobContainer

    class Response:
        ok = False
        status_code = 403

    monkeypatch.setattr(requests, "request", lambda method, url, **kwargs: Response())

    with pytest.raises(StorageError) as error:
        BlobContainer.from_env().upload("raw/x.json.gz", b"data", "application/gzip")

    assert str(error.value) == "PUT failed: HTTP 403"
