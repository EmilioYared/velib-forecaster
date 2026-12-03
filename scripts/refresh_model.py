"""Ask the running service to load the current champion, and check which version it now serves.

    ADMIN_TOKEN=... python scripts/refresh_model.py https://app.example --expect-version 2

Standard library only. The service may be asleep or restarting, so connection errors and
gateway errors are retried. Exit codes: 0 the expected version is serving, 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any

RETRY_STATUSES = {502, 503, 504}


def reload_once(base: str, token: str, timeout: float = 120) -> tuple[int, Any]:
    request = urllib.request.Request(
        f"{base}/admin/reload", method="POST", data=b"", headers={"X-Admin-Token": token}
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.status, json.loads(response.read())
    except urllib.error.HTTPError as error:
        body = error.read()
        try:
            return error.code, json.loads(body)
        except ValueError:
            return error.code, body.decode(errors="replace")[:200]


def refresh(base: str, token: str, expect_version: str, timeout: float) -> int:
    deadline = time.monotonic() + timeout
    last: Any = None
    while time.monotonic() < deadline:
        try:
            status, body = reload_once(base, token)
        except OSError as error:
            last = repr(error)
            time.sleep(5)
            continue
        last = (status, body)
        if status == 200:
            serving = str(body["model_version"])
            print(f"reloaded: version {body['previous_version']} -> {serving}")
            if serving == expect_version:
                return 0
            print(f"FAIL: expected version {expect_version}, the service loaded {serving}")
            return 1
        if isinstance(body, dict) and body.get("status") == "reload_failed":
            print(
                f"FAIL: the service could not load the new champion and keeps serving "
                f"version {body['model_version']}: {body['reason']}"
            )
            return 1
        if status in (401, 403):
            print(f"FAIL: reload refused with HTTP {status}")
            return 1
        if status not in RETRY_STATUSES:
            print(f"FAIL: unexpected answer HTTP {status}: {body}")
            return 1
        time.sleep(5)
    print(f"FAIL: no usable answer after {timeout:.0f}s, last: {last}")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("--expect-version", required=True)
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    token = os.environ.get("ADMIN_TOKEN", "")
    if not token:
        print("FAIL: ADMIN_TOKEN is not set")
        return 1
    return refresh(args.base_url.rstrip("/"), token, args.expect_version, args.timeout)


if __name__ == "__main__":
    sys.exit(main())
