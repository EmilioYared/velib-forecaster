"""Send rows of a dataset to the API, one what-if request per row. Used to exercise monitoring.

    python scripts/replay.py --file data/v2/train.parquet --shuffle     normal traffic
    python scripts/replay.py --file data/v2/train.parquet --shift 0.2   stations emptied: drift
    python scripts/replay.py --file data/v2/train.parquet --broken      requests that fail (5xx)

Normal traffic means shuffled rows from the champion's own training data. `--broken` needs the
API started with FAULT_INJECTION=true, which is only ever set for local alert drills.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.error
import urllib.request
import uuid
from collections import Counter

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--file", required=True, help="train.parquet or eval.parquet")
    parser.add_argument("--url", default="http://localhost:8000/predict")
    parser.add_argument("--rate", type=float, default=20, help="requests per second")
    parser.add_argument("--limit", type=int, default=1000, help="number of rows to send")
    parser.add_argument("--shuffle", action="store_true", help="send the rows in random order")
    parser.add_argument("--seed", type=int, default=None, help="seed for --shuffle")
    parser.add_argument(
        "--shift",
        type=float,
        default=None,
        help="multiply the bikes of every row by this factor, keeping the station size",
    )
    parser.add_argument("--broken", action="store_true", help="ask the API to fail each request")
    args = parser.parse_args()

    rows = pd.read_parquet(args.file, columns=["station_id", "ts", "bikes", "docks"])
    if args.shuffle:
        rows = rows.sample(frac=1, random_state=args.seed)
    rows = rows.head(args.limit).copy()
    if args.shift is not None:
        size = rows["bikes"] + rows["docks"]
        rows["bikes"] = (rows["bikes"] * args.shift).round().clip(0, size).astype(int)
        rows["docks"] = size - rows["bikes"]
    rows = rows[rows["bikes"] + rows["docks"] > 0]

    statuses: Counter[int | str] = Counter()
    for row in rows.itertuples(index=False):
        payload = {
            "station_id": int(row.station_id),
            "bikes": int(row.bikes),
            "docks": int(row.docks),
            "ts": row.ts.isoformat(),
        }
        headers = {"Content-Type": "application/json", "X-Request-ID": uuid.uuid4().hex[:12]}
        if args.broken:
            headers["X-Simulate-Failure"] = "1"
        request = urllib.request.Request(
            args.url, data=json.dumps(payload).encode(), method="POST", headers=headers
        )
        try:
            with urllib.request.urlopen(request, timeout=10) as response:
                statuses[response.status] += 1
        except urllib.error.HTTPError as error:
            statuses[error.code] += 1
        except urllib.error.URLError:
            statuses["unreachable"] += 1
        time.sleep(1 / args.rate)

    print("Responses by status:", dict(statuses))


if __name__ == "__main__":
    main()
