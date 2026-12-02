"""The data contract. A dataset version that breaks it must stop the pipeline before training.

python -m ml.contract data/v1
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from ml.model import LOCAL_TIMEZONE

COLUMNS = {
    "station_id": "int64",
    "ts": "timestamp in UTC",
    "bikes": "int32",
    "docks": "int32",
    "target": "int32",
}
MAX_COUNT = 150
MIN_STATIONS = 1000
MIN_ROWS = {"train": 100_000, "eval": 20_000}


class ContractError(ValueError):
    """The dataset breaks the contract. The message lists every violation found."""


def check_table(table: pd.DataFrame, name: str, slot_minutes: int) -> list[str]:
    """Problems in one split. An empty list means the split respects the contract."""
    problems: list[str] = []
    missing = [column for column in COLUMNS if column not in table.columns]
    if missing:
        return [f"{name}: missing columns {missing}"]
    for column, expected in COLUMNS.items():
        dtype = table[column].dtype
        if column == "ts":
            valid = isinstance(dtype, pd.DatetimeTZDtype) and str(dtype.tz) == "UTC"
        else:
            valid = str(dtype) == expected
        if not valid:
            problems.append(f"{name}: {column} is {dtype}, expected {expected}")
    if problems:
        return problems

    if len(table) < MIN_ROWS[name]:
        problems.append(f"{name}: {len(table)} rows, expected at least {MIN_ROWS[name]}")
    nulls = table[list(COLUMNS)].isna().sum()
    for column, count in nulls[nulls > 0].items():
        problems.append(f"{name}: {count} missing values in {column}")
    for column in ("bikes", "docks", "target"):
        out_of_range = int(((table[column] < 0) | (table[column] > MAX_COUNT)).sum())
        if out_of_range:
            problems.append(f"{name}: {out_of_range} rows with {column} outside 0..{MAX_COUNT}")
    empty = int((table["bikes"] + table["docks"] <= 0).sum())
    if empty:
        problems.append(f"{name}: {empty} rows where the station has no bikes and no docks")
    if int((table["station_id"] <= 0).sum()):
        problems.append(f"{name}: station_id must be positive")
    duplicates = int(table.duplicated(["station_id", "ts"]).sum())
    if duplicates:
        problems.append(f"{name}: {duplicates} duplicate (station_id, ts) rows")
    off_grid = int((table["ts"].dt.minute % slot_minutes != 0).sum())
    off_grid += int((table["ts"].dt.second != 0).sum())
    if off_grid:
        problems.append(f"{name}: {off_grid} timestamps are not on the {slot_minutes}-minute grid")
    stations = table["station_id"].nunique()
    if stations < MIN_STATIONS:
        problems.append(f"{name}: {stations} stations, expected at least {MIN_STATIONS}")
    return problems


def check_days(table: pd.DataFrame, name: str, days: list[str]) -> list[str]:
    local_day = table["ts"].dt.tz_convert(LOCAL_TIMEZONE).dt.strftime("%Y-%m-%d")
    outside = int(((local_day < days[0]) | (local_day > days[1])).sum())
    return [f"{name}: {outside} rows outside {days[0]}..{days[1]}"] if outside else []


def check_separation(train: pd.DataFrame, evaluation: pd.DataFrame, horizon: int) -> list[str]:
    """Training must end before the hold-out starts, including the time of its targets."""
    last_target = train["ts"].max() + pd.Timedelta(minutes=horizon)
    first_eval = evaluation["ts"].min()
    if last_target >= first_eval:
        return [
            f"train and eval overlap: the last training target is at {last_target}, "
            f"the hold-out starts at {first_eval}"
        ]
    return []


def validate(dataset_dir: Path) -> dict[str, int]:
    """Raise ContractError when the dataset version breaks the contract."""
    meta_path = dataset_dir / "meta.json"
    files = [meta_path, dataset_dir / "train.parquet", dataset_dir / "eval.parquet"]
    absent = [path.name for path in files if not path.exists()]
    if absent:
        raise ContractError(f"missing files in {dataset_dir}: {absent}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    train = pd.read_parquet(dataset_dir / "train.parquet")
    evaluation = pd.read_parquet(dataset_dir / "eval.parquet")

    slot, horizon = meta["slot_minutes"], meta["horizon_minutes"]
    problems = check_table(train, "train", slot) + check_table(evaluation, "eval", slot)
    if not problems:
        problems += check_days(train, "train", meta["train_days"])
        problems += check_days(evaluation, "eval", meta["eval_days"])
        problems += check_separation(train, evaluation, horizon)
        for name, table in (("train", train), ("eval", evaluation)):
            if len(table) != meta["rows"][name]:
                problems.append(
                    f"{name}: {len(table)} rows but meta.json says {meta['rows'][name]}"
                )
    if problems:
        raise ContractError("; ".join(problems))
    return {"train": len(train), "eval": len(evaluation)}


if __name__ == "__main__":
    try:
        rows = validate(Path(sys.argv[1]))
    except ContractError as error:
        print(f"CONTRACT VIOLATION: {error}", file=sys.stderr)
        sys.exit(1)
    print(f"contract ok: {rows}")
