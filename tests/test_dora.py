"""The delivery metrics, on a small hand-made deploy history."""

from __future__ import annotations

from datetime import timedelta

from scripts.dora import compute, human, render


def run(sha: str, conclusion: str, at: str) -> dict:
    return {"head_sha": sha, "conclusion": conclusion, "updated_at": at}


def commit(at: str, parents: int = 1) -> dict:
    return {"parents": [{}] * parents, "commit": {"author": {"date": at}}}


HISTORY = [
    run("a", "success", "2026-12-01T10:00:00Z"),
    run("b", "success", "2026-12-03T10:00:00Z"),
    run("c", "failure", "2026-12-05T10:00:00Z"),
    run("d", "success", "2026-12-05T10:30:00Z"),
    run("e", "success", "2026-12-08T10:00:00Z"),
    run("x", "cancelled", "2026-12-08T11:00:00Z"),
]
COMMITS = {
    ("a", "b"): [commit("2026-12-03T08:00:00Z"), commit("2026-12-03T09:00:00Z", parents=2)],
    ("b", "d"): [commit("2026-12-05T06:30:00Z")],
    ("d", "e"): [commit("2026-12-07T10:00:00Z"), commit("2026-12-08T04:00:00Z")],
}


def between(base: str, head: str) -> list[dict]:
    return COMMITS[(base, head)]


def test_metrics_from_a_known_history():
    result = compute(HISTORY, between)

    assert (result["deploys"], result["successful"], result["failed"]) == (5, 4, 1)
    assert result["frequency_per_week"] == 4.0
    assert result["change_failure_rate"] == 0.2
    assert result["time_to_restore_median"] == timedelta(minutes=30)
    # Lead times: 2 h, 4 h, 24 h and 6 h. The merge commit is not counted.
    assert result["changes"] == 4
    assert result["lead_time_median"] == timedelta(hours=5)


def test_no_failure_means_no_restore_time():
    result = compute(HISTORY[:2], between)

    assert result["failed"] == 0
    assert result["time_to_restore_median"] is None
    assert "no failed deploy so far" in render(result, "owner/repo")


def test_empty_history_renders_without_numbers():
    text = render(compute([], between), "owner/repo")

    assert "| Deployment frequency | n/a" in text
    assert "| Change failure rate | n/a" in text


def test_report_is_a_markdown_table():
    text = render(compute(HISTORY, between), "owner/repo")

    assert "| Deployment frequency | 4.0 per week | 4 successful production deploys |" in text
    assert "| Change failure rate | 20% | 1 failed of 5 deploy runs |" in text
    assert "| Time to restore (median) | 30 min |" in text


def test_durations_read_naturally():
    assert human(timedelta(minutes=42)) == "42 min"
    assert human(timedelta(hours=5)) == "5.0 h"
    assert human(timedelta(days=3)) == "3.0 days"
    assert human(None) == "n/a"
