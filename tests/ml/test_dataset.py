"""Dataset building and the data contract, on small hand-made tables."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from ml import contract
from ml.build_dataset import add_target, snap_to_grid, split, utc_days
from ml.contract import ContractError, check_separation, check_table, validate


def raw_rows(times: list[str], bikes: list[int], station: int = 1, **flags: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "fetched_at": pd.to_datetime(times, utc=True),
            "station_id": station,
            "mechanical": bikes,
            "ebike": 0,
            "docks": [20 - count for count in bikes],
            "is_installed": flags.get("is_installed", 1),
            "is_renting": flags.get("is_renting", 1),
        }
    )


class TestSnapToGrid:
    def test_last_report_in_each_slot_wins(self):
        raw = raw_rows(["2026-10-06 08:01", "2026-10-06 08:13", "2026-10-06 08:16"], [5, 7, 9])

        grid = snap_to_grid(raw, 15)

        assert grid["bikes"].tolist() == [7, 9]
        assert grid["ts"].dt.strftime("%H:%M").tolist() == ["08:00", "08:15"]

    def test_stations_out_of_service_are_dropped(self):
        raw = pd.concat(
            [
                raw_rows(["2026-10-06 08:01"], [5], station=1),
                raw_rows(["2026-10-06 08:01"], [5], station=2, is_renting=0),
                raw_rows(["2026-10-06 08:01"], [5], station=3, is_installed=0),
            ]
        )

        assert snap_to_grid(raw, 15)["station_id"].tolist() == [1]

    def test_rows_with_no_bikes_and_no_docks_are_dropped(self):
        raw = raw_rows(["2026-10-06 08:01", "2026-10-06 08:16"], [5, 0])
        raw.loc[1, "docks"] = 0

        assert len(snap_to_grid(raw, 15)) == 1


class TestTarget:
    def test_target_is_the_count_exactly_one_hour_later(self):
        raw = raw_rows(["2026-10-06 08:00", "2026-10-06 08:15", "2026-10-06 09:00"], [5, 6, 11])

        table = add_target(snap_to_grid(raw, 15), 60)

        assert len(table) == 1
        assert table.iloc[0][["bikes", "target"]].tolist() == [5, 11]

    def test_target_never_comes_from_another_station(self):
        raw = pd.concat(
            [
                raw_rows(["2026-10-06 08:00"], [5], station=1),
                raw_rows(["2026-10-06 09:00"], [11], station=2),
            ]
        )

        assert add_target(snap_to_grid(raw, 15), 60).empty


def table(times: list[str], station: int = 1) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "station_id": station,
            "ts": pd.to_datetime(times, utc=True),
            "bikes": 5,
            "docks": 15,
            "target": 6,
        }
    ).astype({"station_id": "int64", "bikes": "int32", "docks": "int32", "target": "int32"})


class TestSplit:
    def test_days_are_paris_local_days(self):
        rows = table(["2026-10-14 21:30", "2026-10-14 22:30"])

        train, evaluation = split(
            rows, ["2026-10-14", "2026-10-14"], ["2026-10-15", "2026-10-15"], 0
        )

        assert train["ts"].dt.hour.tolist() == [21]
        assert evaluation["ts"].dt.hour.tolist() == [22]

    def test_training_rows_whose_target_is_in_the_hold_out_are_dropped(self):
        rows = table(
            ["2026-10-14 20:45", "2026-10-14 21:00", "2026-10-14 21:45", "2026-10-14 22:00"]
        )

        train, evaluation = split(
            rows, ["2026-10-14", "2026-10-14"], ["2026-10-15", "2026-10-15"], 60
        )

        assert train["ts"].dt.strftime("%H:%M").tolist() == ["20:45"]
        assert evaluation["ts"].dt.strftime("%H:%M").tolist() == ["22:00"]
        assert check_separation(train, evaluation, 60) == []

    def test_raw_days_cover_the_utc_edges(self):
        assert utc_days("2026-10-06", "2026-10-07") == [
            "2026-10-05",
            "2026-10-06",
            "2026-10-07",
            "2026-10-08",
        ]


@pytest.fixture
def small_limits(monkeypatch):
    monkeypatch.setattr(contract, "MIN_ROWS", {"train": 1, "eval": 1})
    monkeypatch.setattr(contract, "MIN_STATIONS", 1)


class TestContractTable:
    def test_valid_table_has_no_problems(self, small_limits):
        assert check_table(table(["2026-10-06 08:00", "2026-10-06 08:15"]), "train", 15) == []

    @pytest.mark.parametrize(
        ("column", "value", "message"),
        [
            ("bikes", -1, "bikes outside"),
            ("docks", 151, "docks outside"),
            ("target", -3, "target outside"),
            ("target", 9999, "target outside"),
            ("station_id", 0, "station_id must be positive"),
        ],
    )
    def test_out_of_range_values(self, small_limits, column, value, message):
        rows = table(["2026-10-06 08:00", "2026-10-06 08:15"])
        rows.loc[0, column] = value

        assert any(message in problem for problem in check_table(rows, "train", 15))

    def test_station_with_no_bikes_and_no_docks(self, small_limits):
        rows = table(["2026-10-06 08:00"])
        rows[["bikes", "docks"]] = 0
        rows = rows.astype({"bikes": "int32", "docks": "int32"})

        assert any("no bikes and no docks" in p for p in check_table(rows, "train", 15))

    def test_missing_column(self, small_limits):
        rows = table(["2026-10-06 08:00"]).drop(columns=["target"])

        assert check_table(rows, "train", 15) == ["train: missing columns ['target']"]

    def test_wrong_type_and_missing_values(self, small_limits):
        rows = table(["2026-10-06 08:00", "2026-10-06 08:15"])
        rows["target"] = [1.0, None]

        assert any("target is float64" in p for p in check_table(rows, "train", 15))

    def test_timestamp_without_timezone(self, small_limits):
        rows = table(["2026-10-06 08:00"])
        rows["ts"] = rows["ts"].dt.tz_localize(None)

        assert any("ts is" in p for p in check_table(rows, "train", 15))

    def test_duplicates_and_off_grid_timestamps(self, small_limits):
        rows = table(["2026-10-06 08:00", "2026-10-06 08:00", "2026-10-06 08:07"])

        problems = check_table(rows, "train", 15)

        assert any("1 duplicate" in p for p in problems)
        assert any("not on the 15-minute grid" in p for p in problems)

    def test_too_few_rows_and_stations(self):
        problems = check_table(table(["2026-10-06 08:00"]), "eval", 15)

        assert any("expected at least 20000" in p for p in problems)
        assert any("1 stations, expected at least 1000" in p for p in problems)


def write_dataset(path: Path, train: pd.DataFrame, evaluation: pd.DataFrame, **meta) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    train.to_parquet(path / "train.parquet", index=False)
    evaluation.to_parquet(path / "eval.parquet", index=False)
    defaults = {
        "slot_minutes": 15,
        "horizon_minutes": 60,
        "train_days": ["2026-10-14", "2026-10-14"],
        "eval_days": ["2026-10-15", "2026-10-15"],
        "rows": {"train": len(train), "eval": len(evaluation)},
    }
    (path / "meta.json").write_text(json.dumps({**defaults, **meta}), encoding="utf-8")
    return path


class TestValidate:
    def test_good_dataset_passes(self, small_limits, tmp_path):
        dataset = write_dataset(tmp_path, table(["2026-10-14 08:00"]), table(["2026-10-15 08:00"]))

        assert validate(dataset) == {"train": 1, "eval": 1}

    def test_overlapping_split_is_rejected(self, small_limits, tmp_path):
        dataset = write_dataset(
            tmp_path,
            table(["2026-10-14 08:00", "2026-10-14 21:30"]),
            table(["2026-10-14 22:00"]),
        )

        with pytest.raises(ContractError, match="train and eval overlap"):
            validate(dataset)

    def test_rows_outside_the_declared_days_are_rejected(self, small_limits, tmp_path):
        dataset = write_dataset(tmp_path, table(["2026-10-12 08:00"]), table(["2026-10-15 08:00"]))

        with pytest.raises(ContractError, match="1 rows outside 2026-10-14"):
            validate(dataset)

    def test_row_count_must_match_the_metadata(self, small_limits, tmp_path):
        dataset = write_dataset(
            tmp_path,
            table(["2026-10-14 08:00"]),
            table(["2026-10-15 08:00"]),
            rows={"train": 500, "eval": 1},
        )

        with pytest.raises(ContractError, match="meta.json says 500"):
            validate(dataset)

    def test_corrupted_values_list_every_violation(self, small_limits, tmp_path):
        train = table(["2026-10-14 08:00", "2026-10-14 08:15"])
        train.loc[0, "bikes"] = -4
        train.loc[1, "target"] = 900
        dataset = write_dataset(tmp_path, train, table(["2026-10-15 08:00"]))

        with pytest.raises(ContractError) as error:
            validate(dataset)

        assert "bikes outside" in str(error.value)
        assert "target outside" in str(error.value)

    def test_missing_files_are_reported(self, tmp_path):
        with pytest.raises(ContractError, match="missing files"):
            validate(tmp_path)


class TestBuild:
    DEFINITIONS = {
        "source": {"name": "test", "url": "https://example.invalid/daily", "license": "ODbL-1.0"},
        "horizon_minutes": 60,
        "slot_minutes": 15,
        "versions": {
            "t1": {
                "description": "two days",
                "train": ["2026-10-14", "2026-10-14"],
                "eval": ["2026-10-15", "2026-10-15"],
            }
        },
    }

    def write_raw(self, raw_dir: Path) -> None:
        """Three stations reporting every 15 minutes from 13 to 16 October (UTC)."""
        raw_dir.mkdir()
        times = pd.date_range("2026-10-13", "2026-10-16 23:45", freq="15min", tz="UTC")
        for day, stamps in pd.Series(times).groupby(times.strftime("%Y-%m-%d")):
            rows = [
                raw_rows([str(t) for t in stamps], [(t.hour + s) % 20 for t in stamps], station=s)
                for s in (1, 2, 3)
            ]
            pd.concat(rows).to_parquet(raw_dir / f"{day}.parquet", index=False)

    def test_build_writes_a_dataset_that_respects_the_contract(self, small_limits, tmp_path):
        from ml.build_dataset import build

        self.write_raw(tmp_path / "raw")

        dataset = build("t1", tmp_path / "raw", tmp_path / "data", self.DEFINITIONS)

        meta = json.loads((dataset / "meta.json").read_text(encoding="utf-8"))
        assert meta["version"] == "t1"
        assert meta["stations"] == {"train": 3, "eval": 3}
        assert sorted(meta["raw_files"]) == [f"2026-10-{day}.parquet" for day in (13, 14, 15, 16)]
        assert all(len(digest) == 64 for digest in meta["raw_files"].values())
        assert validate(dataset) == meta["rows"]
        # 96 slots per station per day, minus the last hour of training (its targets are held out).
        assert meta["rows"] == {"train": 3 * (96 - 4), "eval": 3 * 96}

    def test_build_is_deterministic(self, small_limits, tmp_path):
        from ml.build_dataset import build

        self.write_raw(tmp_path / "raw")
        first = build("t1", tmp_path / "raw", tmp_path / "a", self.DEFINITIONS)
        second = build("t1", tmp_path / "raw", tmp_path / "b", self.DEFINITIONS)

        for name in ("train.parquet", "eval.parquet", "meta.json"):
            assert (first / name).read_bytes() == (second / name).read_bytes()
