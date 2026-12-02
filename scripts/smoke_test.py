"""Smoke test a running service: wait for readiness, then make one real prediction.

Used against the CI container, the staging container and the production URL. Standard library
only, so it runs anywhere.

    python scripts/smoke_test.py http://localhost:8000 --station 1001 --expect-version test-1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
from typing import Any


def call(url: str, payload: dict[str, Any] | None = None, timeout: float = 10) -> tuple[int, Any]:
    data = json.dumps(payload).encode() if payload is not None else None
    request = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read() or b"null")
    except urllib.error.HTTPError as error:
        body = error.read()
        try:
            return error.code, json.loads(body)
        except ValueError:
            return error.code, body.decode(errors="replace")


def wait_until_ready(base: str, timeout: float) -> Any:
    deadline = time.monotonic() + timeout
    last: Any = None
    while time.monotonic() < deadline:
        try:
            status, last = call(f"{base}/ready")
            if status == 200:
                return last
        except OSError as error:
            last = repr(error)
        time.sleep(2)
    raise SystemExit(f"FAIL: not ready after {timeout:.0f}s, last answer: {last}")


def wait_for_revision(base: str, revision: str, timeout: float) -> None:
    """A deploy takes time to go live. Wait until the expected build answers."""
    deadline = time.monotonic() + timeout
    last: Any = None
    while time.monotonic() < deadline:
        try:
            status, body = call(f"{base}/health")
            last = body
            if status == 200 and isinstance(body, dict) and body.get("revision") == revision:
                print(f"ok: build revision {revision} is serving")
                return
        except OSError as error:
            last = repr(error)
        time.sleep(5)
    raise SystemExit(f"FAIL: revision {revision} not serving after {timeout:.0f}s, last: {last}")


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"FAIL: {message}")
    print(f"ok: {message}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("--station", type=int, required=True)
    parser.add_argument("--expect-version", help="fail unless this model version is serving")
    parser.add_argument("--expect-revision", help="wait until this build revision is serving")
    parser.add_argument("--ready-timeout", type=float, default=120)
    parser.add_argument("--live", action="store_true", help="use the station's live state")
    args = parser.parse_args()
    base = args.base_url.rstrip("/")

    if args.expect_revision:
        wait_for_revision(base, args.expect_revision, args.ready_timeout)
    ready = wait_until_ready(base, args.ready_timeout)
    print(f"ok: ready, model version {ready['model_version']}")

    status, info = call(f"{base}/model-info")
    check(status == 200, f"/model-info answers 200 (got {status})")

    payload: dict[str, Any] = {"station_id": args.station}
    if not args.live:
        payload.update(bikes=5, docks=15)
    status, body = call(f"{base}/predict", payload)
    check(status == 200, f"/predict answers 200 (got {status}: {body})")
    check(
        0 <= body["predicted_bikes"] <= body["capacity"],
        f"prediction {body['predicted_bikes']} is within 0..{body['capacity']}",
    )
    check(
        body["model"]["version"] == info["version"] == ready["model_version"],
        f"prediction, /model-info and /ready agree on version {info['version']}",
    )
    if args.expect_version:
        check(
            body["model"]["version"] == args.expect_version,
            f"serving the expected version {args.expect_version} (got {body['model']['version']})",
        )

    status, _ = call(f"{base}/predict", {"station_id": args.station, "bikes": -1, "docks": 5})
    check(status == 422, f"invalid input is rejected with 422 (got {status})")
    print("smoke test passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
