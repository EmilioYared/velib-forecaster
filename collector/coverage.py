"""Report how complete one day of collected snapshots is.

Run with `python -m collector.coverage --date 2026-12-01`. One snapshot is expected per
15-minute slot, so 96 per day. Exits 1 when the day has fewer than --min snapshots.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta

from collector.storage import BlobContainer, ConfigError, StorageError

SLOT_MINUTES = 15
SLOTS_PER_DAY = 24 * 60 // SLOT_MINUTES
_NAME = re.compile(r"/(\d{2})(\d{2})\.json\.gz$")


@dataclass(frozen=True)
class Coverage:
    day: date
    snapshots: int
    slots_covered: int
    largest_gap_minutes: int

    @property
    def share(self) -> float:
        return self.slots_covered / SLOTS_PER_DAY


def minutes_of_day(names: list[str]) -> list[int]:
    """Extract the minute of the day from blob names. Names that do not match are ignored."""
    minutes = []
    for name in names:
        match = _NAME.search(name)
        if match:
            hour, minute = int(match.group(1)), int(match.group(2))
            if hour < 24 and minute < 60:
                minutes.append(hour * 60 + minute)
    return sorted(minutes)


def compute(day: date, names: list[str]) -> Coverage:
    minutes = minutes_of_day(names)
    slots = {minute // SLOT_MINUTES for minute in minutes}
    # The gap is measured across the whole day, including before the first and after the last.
    edges = [0, *minutes, 24 * 60]
    largest_gap = max(later - earlier for earlier, later in zip(edges, edges[1:], strict=False))
    return Coverage(day, len(minutes), len(slots), largest_gap)


def render(coverage: Coverage) -> str:
    return (
        f"| Day | Snapshots | Slots covered | Coverage | Largest gap |\n"
        f"|---|---|---|---|---|\n"
        f"| {coverage.day} | {coverage.snapshots} | {coverage.slots_covered} / {SLOTS_PER_DAY} "
        f"| {coverage.share:.0%} | {coverage.largest_gap_minutes} min |\n"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    yesterday = datetime.now(UTC).date() - timedelta(days=1)
    parser.add_argument("--date", type=date.fromisoformat, default=yesterday, help="UTC day")
    parser.add_argument("--min", type=int, default=0, help="fail below this many snapshots")
    args = parser.parse_args(argv)

    try:
        container = BlobContainer.from_env()
        names = container.list_names(args.date.strftime("raw/%Y/%m/%d/"))
    except ConfigError as exc:
        print(f"configuration error: {exc}", file=sys.stderr)
        return 2
    except StorageError as exc:
        print(f"storage error: {exc}", file=sys.stderr)
        return 1

    coverage = compute(args.date, names)
    table = render(coverage)
    print(table)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(table)
    return 1 if coverage.snapshots < args.min else 0


if __name__ == "__main__":
    sys.exit(main())
