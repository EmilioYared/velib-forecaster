"""Gate a load test: fail when requests failed or the 95th percentile is too slow.

python scripts/check_load.py build/load_stats.csv --max-p95-ms 500
"""

from __future__ import annotations

import argparse
import csv
import sys


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stats_csv")
    parser.add_argument("--max-p95-ms", type=float, default=500)
    parser.add_argument("--min-requests", type=int, default=100)
    args = parser.parse_args()

    with open(args.stats_csv, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    total = next(row for row in rows if row["Name"] == "Aggregated")
    requests, failures = int(total["Request Count"]), int(total["Failure Count"])
    p95, rate = float(total["95%"]), float(total["Requests/s"])

    print("| Requests | Failures | Requests/s | Median ms | p95 ms | Limit p95 ms |")
    print("|---|---|---|---|---|---|")
    median = total["50%"]
    print(
        f"| {requests} | {failures} | {rate:.1f} | {median} | {p95:.0f} | {args.max_p95_ms:.0f} |"
    )

    problems = []
    if requests < args.min_requests:
        problems.append(f"only {requests} requests, expected at least {args.min_requests}")
    if failures:
        problems.append(f"{failures} requests failed")
    if p95 > args.max_p95_ms:
        problems.append(f"p95 {p95:.0f} ms is above {args.max_p95_ms:.0f} ms")
    for problem in problems:
        print(f"FAIL: {problem}", file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
