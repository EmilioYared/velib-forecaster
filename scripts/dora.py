"""The four DORA metrics for this repository, from its production deploy history.

    GITHUB_TOKEN=... GITHUB_REPOSITORY=owner/repo python scripts/dora.py

- Deployment frequency: successful production deploys per week.
- Lead time for changes: from a commit being written to it running in production.
- Change failure rate: share of deploys whose run failed (the live check or the deploy itself).
- Time to restore: from a failed deploy to the next successful one.

Standard library only. Prints Markdown.
"""

from __future__ import annotations

import json
import os
import statistics
import sys
import urllib.request
from datetime import datetime, timedelta
from typing import Any

API = "https://api.github.com"
WORKFLOW = "deploy.yml"


def get(path: str) -> Any:
    request = urllib.request.Request(
        f"{API}{path}",
        headers={
            "Authorization": f"Bearer {os.environ['GITHUB_TOKEN']}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        },
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.loads(response.read())


def when(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def human(delta: timedelta | None) -> str:
    if delta is None:
        return "n/a"
    minutes = delta.total_seconds() / 60
    if minutes < 90:
        return f"{minutes:.0f} min"
    hours = minutes / 60
    return f"{hours:.1f} h" if hours < 48 else f"{hours / 24:.1f} days"


def median(deltas: list[timedelta]) -> timedelta | None:
    if not deltas:
        return None
    return timedelta(seconds=statistics.median(delta.total_seconds() for delta in deltas))


def compute(runs: list[dict[str, Any]], commits_between: Any) -> dict[str, Any]:
    """`runs`: completed deploy runs, oldest first. `commits_between(base, head)` lists commits."""
    done = [run for run in runs if run["conclusion"] in ("success", "failure")]
    good = [run for run in done if run["conclusion"] == "success"]
    failed = [run for run in done if run["conclusion"] == "failure"]

    frequency = None
    if good:
        span = max((when(good[-1]["updated_at"]) - when(good[0]["updated_at"])).days, 1)
        frequency = len(good) / (span / 7) if len(good) > 1 else float(len(good))

    lead_times: list[timedelta] = []
    for previous, current in zip(good, good[1:], strict=False):
        deployed = when(current["updated_at"])
        for commit in commits_between(previous["head_sha"], current["head_sha"]):
            # Merge commits carry no change of their own.
            if len(commit["parents"]) < 2:
                lead_times.append(deployed - when(commit["commit"]["author"]["date"]))

    restores: list[timedelta] = []
    for failure in failed:
        later = [run for run in good if when(run["updated_at"]) > when(failure["updated_at"])]
        if later:
            restores.append(when(later[0]["updated_at"]) - when(failure["updated_at"]))

    return {
        "deploys": len(done),
        "successful": len(good),
        "failed": len(failed),
        "frequency_per_week": frequency,
        "lead_time_median": median(lead_times),
        "changes": len(lead_times),
        "change_failure_rate": len(failed) / len(done) if done else None,
        "time_to_restore_median": median(restores),
        "first": good[0]["updated_at"] if good else None,
        "last": good[-1]["updated_at"] if good else None,
    }


def render(result: dict[str, Any], repository: str) -> str:
    frequency = result["frequency_per_week"]
    rate = result["change_failure_rate"]
    per_week = "n/a" if frequency is None else f"{frequency:.1f} per week"
    restore = (
        human(result["time_to_restore_median"]) if result["failed"] else "no failed deploy so far"
    )
    return "\n".join(
        [
            f"## DORA metrics for `{repository}`",
            "",
            "| Metric | Value | From |",
            "|---|---|---|",
            f"| Deployment frequency | {per_week} "
            f"| {result['successful']} successful production deploys |",
            f"| Lead time for changes (median) | {human(result['lead_time_median'])} "
            f"| {result['changes']} commits, from authored to running in production |",
            f"| Change failure rate | {'n/a' if rate is None else f'{rate:.0%}'} "
            f"| {result['failed']} failed of {result['deploys']} deploy runs |",
            f"| Time to restore (median) | {restore} | failed deploy to next successful deploy |",
            "",
            f"Period: {result['first'] or 'n/a'} to {result['last'] or 'n/a'}. "
            "Source: runs of the Deploy workflow on `main`. Rollback drills count as failed "
            "deploys, because the run fails on purpose.",
            "",
        ]
    )


def main() -> int:
    repository = os.environ.get("GITHUB_REPOSITORY", "EmilioYared/velib-forecaster")
    listing = get(
        f"/repos/{repository}/actions/workflows/{WORKFLOW}/runs?status=completed&per_page=100"
    )
    runs = sorted(listing["workflow_runs"], key=lambda run: run["updated_at"])

    def commits_between(base: str, head: str) -> list[dict[str, Any]]:
        commits: list[dict[str, Any]] = get(f"/repos/{repository}/compare/{base}...{head}")[
            "commits"
        ]
        return commits

    print(render(compute(runs, commits_between), repository))
    return 0


if __name__ == "__main__":
    sys.exit(main())
