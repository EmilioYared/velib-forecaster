"""Data drift: how far recent inputs have moved from what the champion was trained on.

The reference is a small **training profile** (bin edges and bin shares per feature), logged as
`training-profile.json` with the run that produced the model. The app loads it with the model,
so after a rollback the drift is measured against the restored model's own training data.

Drift is the Population Stability Index (PSI). 0 means identical distributions. By the usual
reading, under 0.10 is stable, 0.10 to 0.20 is a moderate shift, and 0.20 or more is a shift
worth investigating. The pipeline and the app both use this module, so the number means the same
thing everywhere.

    python -m ml.drift data/v1 --model-name velib-forecaster --version 1   # backfill a profile
"""

from __future__ import annotations

import argparse
import math
from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np

DRIFT_THRESHOLD = 0.20
BINS = 10
PROFILE_ARTIFACT = "training-profile.json"
_EPSILON = 1e-4

# The station's state and its learned habits. `hour` and `dow` are left out on purpose: requests
# arriving within a short window all share the same time of day, so they would always look
# "drifted" against two weeks of training data without anything being wrong.
DRIFT_FEATURES = ["bikes", "docks", "capacity", "fill", "st_fill", "st_flow"]


def _shares(values: np.ndarray, edges: list[float]) -> tuple[list[float], float]:
    """Share of the non-missing values in each bin, and the share of missing values."""
    missing = np.isnan(values)
    present = values[~missing]
    counts = np.bincount(np.searchsorted(edges, present, side="right"), minlength=len(edges) + 1)
    total = max(len(present), 1)
    return (counts / total).tolist(), float(missing.mean()) if len(values) else 0.0


def training_profile(features: Mapping[str, Any], rows: int | None = None) -> dict[str, Any]:
    """Summarise the training features. `features` maps a feature name to its column."""
    profile: dict[str, Any] = {"bins": BINS, "threshold": DRIFT_THRESHOLD, "features": {}}
    for name in DRIFT_FEATURES:
        values = np.asarray(features[name], dtype=float)
        present = values[~np.isnan(values)]
        quantiles = np.quantile(present, np.linspace(0, 1, BINS + 1)[1:-1]) if len(present) else []
        edges = sorted({float(edge) for edge in quantiles})
        shares, missing = _shares(values, edges)
        profile["features"][name] = {"edges": edges, "shares": shares, "missing": missing}
        rows = len(values) if rows is None else rows
    profile["rows"] = rows
    return profile


def psi(reference: Mapping[str, Any], values: Iterable[float]) -> float:
    """Population Stability Index of `values` against one feature of a training profile."""
    array = np.asarray(list(values), dtype=float)
    if len(array) == 0:
        return 0.0
    shares, missing = _shares(array, list(reference["edges"]))
    # Rescale the bin shares so that, with the missing share, each side sums to one.
    expected = [share * (1 - reference["missing"]) for share in reference["shares"]]
    actual = [share * (1 - missing) for share in shares]
    expected.append(reference["missing"])
    actual.append(missing)
    total = 0.0
    for e, a in zip(expected, actual, strict=True):
        e, a = max(e, _EPSILON), max(a, _EPSILON)
        total += (a - e) * math.log(a / e)
    return float(total)


def compare(profile: Mapping[str, Any], window: Iterable[Mapping[str, float]]) -> dict[str, float]:
    """Drift of every monitored feature over a window of recent feature rows."""
    rows = list(window)
    result = {}
    for name, reference in profile["features"].items():
        values = [row.get(name, math.nan) for row in rows]
        result[name] = psi(reference, [math.nan if value is None else value for value in values])
    return result


def main() -> int:
    """Attach a training profile to the run behind a registered version that lacks one."""
    import mlflow
    import pandas as pd

    from ml.registry import Registry

    parser = argparse.ArgumentParser(description=main.__doc__)
    parser.add_argument("dataset_dir")
    parser.add_argument("--model-name", required=True)
    parser.add_argument("--version", required=True)
    args = parser.parse_args()

    registry = Registry(args.model_name)
    version = registry.get(args.version)
    if version.run_id is None:
        raise SystemExit(f"version {args.version} has no run")
    model = registry.load(args.version).unwrap_python_model()
    train = pd.read_parquet(f"{args.dataset_dir}/train.parquet")
    profile = training_profile(model.features(train))
    mlflow.tracking.MlflowClient().log_dict(version.run_id, profile, PROFILE_ARTIFACT)
    print(f"logged {PROFILE_ARTIFACT} to run {version.run_id} ({profile['rows']} rows)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
