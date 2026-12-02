from __future__ import annotations

from datetime import date

import requests

from collector.coverage import compute, main, minutes_of_day, render
from collector.storage import BlobContainer

DAY = date(2026, 12, 1)


def names(*times: str) -> list[str]:
    return [f"raw/2026/12/01/{time}.json.gz" for time in times]


def every_quarter_hour() -> list[str]:
    return names(*[f"{hour:02d}{minute:02d}" for hour in range(24) for minute in (0, 15, 30, 45)])


class TestMinutesOfDay:
    def test_names_are_parsed_and_sorted(self):
        assert minutes_of_day(names("0115", "0000", "2345")) == [0, 75, 1425]

    def test_other_blobs_are_ignored(self):
        mixed = [*names("0000"), "raw/2026/12/01/notes.txt", "raw/2026/12/01/9999.json.gz"]

        assert minutes_of_day(mixed) == [0]


class TestCompute:
    def test_full_day(self):
        coverage = compute(DAY, every_quarter_hour())

        assert (coverage.snapshots, coverage.slots_covered) == (96, 96)
        assert coverage.share == 1.0
        assert coverage.largest_gap_minutes == 15

    def test_empty_day(self):
        coverage = compute(DAY, [])

        assert (coverage.snapshots, coverage.slots_covered) == (0, 0)
        assert coverage.largest_gap_minutes == 24 * 60

    def test_gap_in_the_middle_of_the_day(self):
        coverage = compute(DAY, names("0000", "0015", "0500", "0515"))

        assert coverage.largest_gap_minutes == 18 * 60 + 45

    def test_two_snapshots_in_one_slot_count_as_one_slot(self):
        coverage = compute(DAY, names("0001", "0007", "0016"))

        assert (coverage.snapshots, coverage.slots_covered) == (3, 2)

    def test_late_runs_still_cover_their_slot(self):
        coverage = compute(DAY, names("0004", "0022", "0041", "0059"))

        assert coverage.slots_covered == 4


def test_render_is_a_markdown_table():
    table = render(compute(DAY, every_quarter_hour()))

    assert "| 2026-12-01 | 96 | 96 / 96 | 100% | 15 min |" in table


class TestMain:
    def test_exit_code_follows_the_minimum(self, monkeypatch, tmp_path, capsys):
        monkeypatch.setenv("AZURE_STORAGE_ACCOUNT", "account")
        monkeypatch.setenv("AZURE_STORAGE_CONTAINER", "container")
        monkeypatch.setenv("AZURE_STORAGE_SAS_TOKEN", "sig=secret-value")
        summary = tmp_path / "summary.md"
        monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
        seen: list[str] = []

        def list_names(self, prefix: str) -> list[str]:
            seen.append(prefix)
            return names("0000", "0015", "0030")

        monkeypatch.setattr(BlobContainer, "list_names", list_names)

        assert main(["--date", "2026-12-01", "--min", "3"]) == 0
        assert main(["--date", "2026-12-01", "--min", "4"]) == 1
        assert seen == ["raw/2026/12/01/", "raw/2026/12/01/"]
        assert "3 / 96" in summary.read_text(encoding="utf-8")

    def test_storage_failure_exits_non_zero_without_the_token(self, monkeypatch, capsys):
        monkeypatch.setenv("AZURE_STORAGE_ACCOUNT", "account")
        monkeypatch.setenv("AZURE_STORAGE_CONTAINER", "container")
        monkeypatch.setenv("AZURE_STORAGE_SAS_TOKEN", "sig=secret-value")
        monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)

        def refuse(method, url, **kwargs):
            raise requests.ConnectionError(f"cannot reach {url}")

        monkeypatch.setattr(requests, "request", refuse)

        assert main(["--date", "2026-12-01"]) == 1
        captured = capsys.readouterr()
        assert "secret-value" not in captured.err + captured.out
