"""Deploy one image to the Render service and wait until Render reports it live.

    RENDER_API_KEY=... RENDER_SERVICE_ID=... python scripts/render_deploy.py ghcr.io/owner/app:tag

Standard library only. Exits non-zero when Render reports the deploy failed or it times out.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from typing import Any

API = "https://api.render.com/v1"
FAILED = {"build_failed", "update_failed", "canceled", "pre_deploy_failed", "deactivated"}


def call(method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
    request = urllib.request.Request(
        f"{API}{path}",
        method=method,
        data=json.dumps(payload).encode() if payload is not None else None,
        headers={
            "Authorization": f"Bearer {os.environ['RENDER_API_KEY']}",
            "Accept": "application/json",
            "Content-Type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=60) as response:
            return json.loads(response.read() or b"null")
    except urllib.error.HTTPError as error:
        raise SystemExit(
            f"Render API {method} {path}: HTTP {error.code} {error.read().decode()}"
        ) from None


def main() -> int:
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    image, service = sys.argv[1], os.environ["RENDER_SERVICE_ID"]
    timeout = float(os.environ.get("RENDER_DEPLOY_TIMEOUT", "900"))

    deploy = call("POST", f"/services/{service}/deploys", {"imageUrl": image})
    deploy_id = deploy["id"]
    print(f"deploy {deploy_id} started for {image}")

    deadline = time.monotonic() + timeout
    status = deploy.get("status", "created")
    while time.monotonic() < deadline:
        status = call("GET", f"/services/{service}/deploys/{deploy_id}")["status"]
        if status == "live":
            print(f"deploy {deploy_id} is live")
            return 0
        if status in FAILED:
            raise SystemExit(f"FAIL: deploy {deploy_id} ended with status {status}")
        time.sleep(10)
    raise SystemExit(f"FAIL: deploy {deploy_id} still {status} after {timeout:.0f}s")


if __name__ == "__main__":
    sys.exit(main())
