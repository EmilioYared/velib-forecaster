"""Build one dataset version from the raw archive: python -m ml.build_dataset v1

Raw snapshots arrive at irregular times. Each station is snapped to a 15-minute grid (last
value in each slot) and the target is the bike count in the slot 60 minutes later. The output
is deterministic for a given version definition and set of raw files.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
import requests
import yaml

from ml.model import LOCAL_TIMEZONE

DEFINITIONS = Path(__file__).with_name("datasets.yaml")
COLUMNS = ["station_id", "ts", "bikes", "docks", "target"]
RAW_COLUMNS = [
    "fetched_at",
    "station_id",
    "mechanical",
    "ebike",
    "docks",
    "is_installed",
    "is_renting",
]


def load_definitions(path: Path = DEFINITIONS) -> dict[str, Any]:
    definitions: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return definitions


def utc_days(first: str, last: str) -> list[str]:
    """UTC days that can contain rows of the Paris days first..last, plus the next for targets."""
    start = date.fromisoformat(first) - timedelta(days=1)
    stop = date.fromisoformat(last) + timedelta(days=1)
    return [(start + timedelta(days=i)).isoformat() for i in range((stop - start).days + 1)]


def fetch_raw(day: str, raw_dir: Path, base_url: str) -> Path | None:
    """Return the raw file for one UTC day, downloading it once. None when the archive lacks it."""
    target = raw_dir / f"{day}.parquet"
    if target.exists():
        return target
    response = requests.get(f"{base_url}/{day}.parquet", timeout=120)
    if response.status_code == 404:
        return None
    response.raise_for_status()
    raw_dir.mkdir(parents=True, exist_ok=True)
    target.write_bytes(response.content)
    return target


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def snap_to_grid(raw: pd.DataFrame, slot_minutes: int) -> pd.DataFrame:
    """One row per station and slot: the last report inside the slot, from stations in service."""
    active = raw[raw["is_installed"].astype(bool) & raw["is_renting"].astype(bool)].copy()
    active["bikes"] = active["mechanical"] + active["ebike"]
    # Some stations report "renting" with no bikes and no docks at all. That is not a usable state.
    active = active[active["bikes"] + active["docks"] > 0]
    active["ts"] = active["fetched_at"].dt.floor(f"{slot_minutes}min")
    latest = active.sort_values("fetched_at").groupby(["station_id", "ts"], as_index=False).last()
    return latest[["station_id", "ts", "bikes", "docks"]]


def add_target(grid: pd.DataFrame, horizon_minutes: int) -> pd.DataFrame:
    """Join each row with the same station's bike count exactly one horizon later."""
    future = grid[["station_id", "ts", "bikes"]].rename(columns={"bikes": "target"})
    future["ts"] = future["ts"] - pd.Timedelta(minutes=horizon_minutes)
    return grid.merge(future, on=["station_id", "ts"], how="inner")


def select_days(table: pd.DataFrame, first: str, last: str) -> pd.DataFrame:
    local_day = table["ts"].dt.tz_convert(LOCAL_TIMEZONE).dt.strftime("%Y-%m-%d")
    return table[(local_day >= first) & (local_day <= last)]


def split(
    table: pd.DataFrame, train: list[str], evaluation: list[str], horizon_minutes: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split. Training rows whose target falls inside the hold-out are dropped."""
    eval_rows = select_days(table, *evaluation)
    train_rows = select_days(table, *train)
    if not eval_rows.empty:
        cutoff = eval_rows["ts"].min() - pd.Timedelta(minutes=horizon_minutes)
        train_rows = train_rows[train_rows["ts"] < cutoff]
    order = ["ts", "station_id"]
    return (
        train_rows.sort_values(order).reset_index(drop=True)[COLUMNS],
        eval_rows.sort_values(order).reset_index(drop=True)[COLUMNS],
    )


def build(version: str, raw_dir: Path, out_dir: Path, definitions: dict[str, Any]) -> Path:
    spec = definitions["versions"][version]
    horizon, slot = definitions["horizon_minutes"], definitions["slot_minutes"]
    days = utc_days(spec["train"][0], spec["eval"][1])
    files = [fetch_raw(day, raw_dir, definitions["source"]["url"]) for day in days]
    present = [path for path in files if path is not None]
    if not present:
        raise SystemExit(f"no raw files found for {version}")

    raw = pd.concat(
        [pd.read_parquet(path, columns=RAW_COLUMNS) for path in present], ignore_index=True
    )
    table = add_target(snap_to_grid(raw, slot), horizon)
    table = table.astype(
        {"station_id": "int64", "bikes": "int32", "docks": "int32", "target": "int32"}
    )
    train, evaluation = split(table, spec["train"], spec["eval"], horizon)

    target_dir = out_dir / version
    target_dir.mkdir(parents=True, exist_ok=True)
    train.to_parquet(target_dir / "train.parquet", index=False, compression="zstd")
    evaluation.to_parquet(target_dir / "eval.parquet", index=False, compression="zstd")
    meta = {
        "version": version,
        "description": spec["description"],
        "source": definitions["source"],
        "horizon_minutes": horizon,
        "slot_minutes": slot,
        "train_days": spec["train"],
        "eval_days": spec["eval"],
        "rows": {"train": len(train), "eval": len(evaluation)},
        "stations": {
            "train": int(train["station_id"].nunique()),
            "eval": int(evaluation["station_id"].nunique()),
        },
        "raw_files": {path.name: sha256(path) for path in present},
    }
    (target_dir / "meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return target_dir


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    args = parser.parse_args()
    definitions = load_definitions()
    if args.version not in definitions["versions"]:
        raise SystemExit(f"unknown version {args.version}: {sorted(definitions['versions'])}")
    target = build(args.version, args.raw_dir, args.out_dir, definitions)
    print(f"built {target}: {(target / 'meta.json').read_text(encoding='utf-8')}")


if __name__ == "__main__":
    main()
