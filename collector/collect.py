"""Fetch one Vélib' snapshot, validate it and store it in Azure Blob Storage.

Run with `python -m collector.collect`. Exits non-zero, without uploading, when the feed
cannot be fetched or fails validation.
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Protocol

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from collector.feed import FeedError, Snapshot, build_snapshot
from collector.storage import BlobContainer, ConfigError, StorageError

DEFAULT_GBFS_BASE_URL = "https://velib-metropole-opendata.smovengo.cloud/opendata/Velib_Metropole"
TIMEOUT_SECONDS = 30
FEED_RETRIES = 3


class Uploader(Protocol):
    def upload(self, name: str, data: bytes, content_type: str) -> None: ...


def feed_session() -> requests.Session:
    """A session that retries transient feed failures, so one 502 does not cost a snapshot."""
    retry = Retry(
        total=FEED_RETRIES,
        backoff_factor=2,
        status_forcelist=(500, 502, 503, 504),
        allowed_methods=("GET",),
    )
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=retry))
    return session


def fetch_json(url: str) -> Any:
    with feed_session() as session:
        response = session.get(url, timeout=TIMEOUT_SECONDS)
        response.raise_for_status()
        return response.json()


def blob_name(fetched_at: datetime) -> str:
    """raw/YYYY/MM/DD/HHMM.json.gz, in UTC."""
    return fetched_at.astimezone(UTC).strftime("raw/%Y/%m/%d/%H%M.json.gz")


def encode(snapshot: Snapshot) -> bytes:
    payload = json.dumps(snapshot.to_dict(), separators=(",", ":")).encode()
    return gzip.compress(payload, mtime=0)


def collect(
    fetch: Callable[[str], Any],
    uploader: Uploader,
    now: datetime,
    base_url: str = DEFAULT_GBFS_BASE_URL,
) -> tuple[str, Snapshot]:
    """Fetch, validate, then upload. Validation happens before any write."""
    base = base_url.rstrip("/")
    status = fetch(f"{base}/station_status.json")
    information = fetch(f"{base}/station_information.json")
    snapshot = build_snapshot(status, information, now)
    name = blob_name(now)
    uploader.upload(name, encode(snapshot), "application/gzip")
    return name, snapshot


def main() -> int:
    try:
        container = BlobContainer.from_env()
        name, snapshot = collect(
            fetch_json,
            container,
            datetime.now(UTC),
            os.environ.get("GBFS_BASE_URL", DEFAULT_GBFS_BASE_URL),
        )
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except FeedError as exc:
        print(f"feed rejected, nothing uploaded: {exc}", file=sys.stderr)
        return 1
    except requests.RequestException as exc:
        print(f"could not fetch the feed: {type(exc).__name__}", file=sys.stderr)
        return 1
    except StorageError as exc:
        print(f"storage error: {exc}", file=sys.stderr)
        return 1
    print(f"stored {name}: {len(snapshot.stations)} stations, {snapshot.rejected} rejected")
    return 0


if __name__ == "__main__":
    sys.exit(main())
