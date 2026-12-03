"""Train a model on one dataset version, evaluate it on the hold-out and log everything to MLflow.

    python -m ml.train data/v1 --run-name baseline

Every run records the Git commit, the dataset version and its DVC hash, the hyperparameters,
the metrics, the model and the evaluation artifacts.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mlflow
import mlflow.pyfunc
import numpy as np
import pandas as pd
import yaml
from sklearn.ensemble import HistGradientBoostingRegressor

from ml.contract import validate
from ml.drift import PROFILE_ARTIFACT, training_profile
from ml.model import (
    FEATURES,
    HORIZON_MINUTES,
    RAW_COLUMNS,
    VelibForecaster,
    add_time_columns,
    build_features,
    fit_profiles,
    leave_one_day_out_flow,
)
from ml.runinfo import EXPERIMENT, git_sha

PARAMS_PATH = Path(__file__).with_name("params.yaml")
SERVING_REQUIREMENTS = Path(__file__).parent.parent / "app" / "requirements.txt"


@dataclass(frozen=True)
class Evaluation:
    metrics: dict[str, float]
    rows: pd.DataFrame  # hold-out rows with `predicted` and `error` columns


def load_params(path: Path = PARAMS_PATH) -> dict[str, Any]:
    params: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8"))
    return params


def flat_params(params: dict[str, Any]) -> dict[str, Any]:
    flat = {
        f"{group}.{key}": value
        for group in ("model", "profile")
        for key, value in params[group].items()
    }
    return {**flat, "seed": params["seed"], "features": ",".join(FEATURES)}


def fit(train: pd.DataFrame, params: dict[str, Any]) -> VelibForecaster:
    """Fit the station profiles and the estimator on training rows only."""
    shrinkage = float(params["profile"]["shrinkage"])
    frame = add_time_columns(train)
    frame["change"] = frame["target"] - frame["bikes"]
    flow, fill = fit_profiles(frame, shrinkage)

    features = build_features(train[RAW_COLUMNS], flow, fill)
    if params["profile"]["leave_one_day_out"]:
        features = features.assign(st_flow=leave_one_day_out_flow(frame, shrinkage).to_numpy())

    estimator = HistGradientBoostingRegressor(
        loss=params["model"]["loss"],
        max_iter=int(params["model"]["max_iter"]),
        learning_rate=float(params["model"]["learning_rate"]),
        random_state=int(params["seed"]),
    )
    estimator.fit(features, frame["change"])
    return VelibForecaster(estimator, flow, fill)


def predict(model: Any, rows: pd.DataFrame) -> np.ndarray:
    """Works for a freshly trained VelibForecaster and for a model loaded from the registry."""
    if isinstance(model, VelibForecaster):
        return np.asarray(model.predict(None, rows[RAW_COLUMNS]))
    return np.asarray(model.predict(rows[RAW_COLUMNS]))


def evaluate(model: Any, evaluation: pd.DataFrame) -> Evaluation:
    """Score a model on hold-out rows. The naive forecast is "the count does not change"."""
    predicted = predict(model, evaluation)
    error = predicted - evaluation["target"].to_numpy()
    naive_error = evaluation["bikes"].to_numpy() - evaluation["target"].to_numpy()
    mae, naive_mae = float(np.abs(error).mean()), float(np.abs(naive_error).mean())
    metrics = {
        "mae": mae,
        "rmse": float(np.sqrt((error**2).mean())),
        "naive_mae": naive_mae,
        "gain_over_naive": (naive_mae - mae) / naive_mae,
        "within_2_bikes": float((np.abs(error) <= 2).mean()),
        "eval_rows": float(len(evaluation)),
    }
    return Evaluation(metrics, evaluation.assign(predicted=predicted, error=error))


def write_artifacts(result: Evaluation, target: Path) -> None:
    """Evaluation evidence: residuals, error by hour of day, and the worst stations."""
    rows = add_time_columns(result.rows)
    rows["abs_error"] = rows["error"].abs()
    rows["naive_abs_error"] = (rows["bikes"] - rows["target"]).abs()

    figure, axis = plt.subplots(figsize=(7, 4))
    axis.hist(rows["error"].clip(-15, 15), bins=61, color="#0b6e63")
    axis.set(
        title="Residuals on the hold-out", xlabel="predicted minus actual (bikes)", ylabel="rows"
    )
    figure.tight_layout()
    figure.savefig(target / "residuals.png", dpi=120)
    plt.close(figure)

    by_hour = rows.groupby("hour_of_day")[["abs_error", "naive_abs_error"]].mean()
    figure, axis = plt.subplots(figsize=(7, 4))
    axis.plot(by_hour.index, by_hour["naive_abs_error"], label="no change", color="#9aa3af")
    axis.plot(by_hour.index, by_hour["abs_error"], label="model", color="#0b6e63")
    axis.set(title="Error by hour of day (Paris)", xlabel="hour", ylabel="MAE (bikes)")
    axis.legend()
    figure.tight_layout()
    figure.savefig(target / "error_by_hour.png", dpi=120)
    plt.close(figure)

    by_station = rows.groupby("station_id")[["abs_error", "naive_abs_error"]].mean()
    by_station.sort_values("abs_error", ascending=False).round(3).to_csv(
        target / "station_errors.csv"
    )
    (target / "metrics.json").write_text(json.dumps(result.metrics, indent=2), encoding="utf-8")


def dvc_hash(dataset_dir: Path) -> str:
    """The md5 that DVC recorded for this dataset version, read from its pointer file."""
    pointer = dataset_dir.with_suffix(".dvc")
    if not pointer.exists():
        return "untracked"
    content = yaml.safe_load(pointer.read_text(encoding="utf-8"))
    return str(content["outs"][0]["md5"])


def serving_requirements() -> list[str]:
    lines = SERVING_REQUIREMENTS.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith(("#", "-"))]


def log_run(
    model: VelibForecaster,
    result: Evaluation,
    params: dict[str, Any],
    dataset_dir: Path,
    run_name: str,
    extra_tags: dict[str, str] | None = None,
) -> str:
    """Log one training run and return its run id."""
    meta = json.loads((dataset_dir / "meta.json").read_text(encoding="utf-8"))
    tags = {
        "git_sha": git_sha(),
        "dataset_version": meta["version"],
        "dvc_md5": dvc_hash(dataset_dir),
        "train_days": " to ".join(meta["train_days"]),
        "eval_days": " to ".join(meta["eval_days"]),
        "horizon_minutes": str(HORIZON_MINUTES),
        **(extra_tags or {}),
    }
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(tags)
        mlflow.log_params(flat_params(params))
        mlflow.log_params({"train_rows": meta["rows"]["train"], "stations": len(model.station_ids)})
        mlflow.log_metrics(result.metrics)
        with tempfile.TemporaryDirectory() as tmp:
            write_artifacts(result, Path(tmp))
            mlflow.log_artifacts(tmp, artifact_path="evaluation")
        mlflow.log_artifact(str(dataset_dir / "meta.json"), artifact_path="dataset")
        mlflow.log_dict(params, "params.yaml")
        # The reference for drift monitoring: how the features looked in training.
        train = pd.read_parquet(dataset_dir / "train.parquet")
        mlflow.log_dict(training_profile(model.features(train)), PROFILE_ARTIFACT)
        mlflow.pyfunc.log_model(
            artifact_path="model",
            python_model=model,
            pip_requirements=serving_requirements(),
            metadata={"dataset_version": meta["version"], "git_sha": tags["git_sha"]},
        )
        return str(run.info.run_id)


def train_on(dataset_dir: Path, params: dict[str, Any]) -> tuple[VelibForecaster, Evaluation]:
    """Validate the dataset, train on its training split and score on its hold-out."""
    validate(dataset_dir)
    model = fit(pd.read_parquet(dataset_dir / "train.parquet"), params)
    return model, evaluate(model, pd.read_parquet(dataset_dir / "eval.parquet"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--run-name", default="training")
    parser.add_argument("--no-log", action="store_true", help="train and print metrics only")
    args = parser.parse_args()
    # MLflow prints a run link with an emoji, which a Windows console cannot encode by default.
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    params = load_params()
    model, result = train_on(args.dataset_dir, params)
    print(json.dumps(result.metrics, indent=2))
    if not args.no_log:
        print(f"run id: {log_run(model, result, params, args.dataset_dir, args.run_name)}")


if __name__ == "__main__":
    main()
