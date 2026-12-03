from __future__ import annotations

import copy
import json
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pytest

from ml import contract
from ml.model import add_time_columns, fit_profiles, leave_one_day_out_flow
from ml.train import dvc_hash, evaluate, fit, flat_params, load_params, log_run, train_on
from scripts.make_test_model import synthetic_rows


def dataset(tmp_path: Path) -> Path:
    """A small dataset version on disk: twelve days of training, two days of hold-out."""
    rows = synthetic_rows()
    rows["target"] = (rows["bikes"] + rows["change"].round()).clip(0, rows["capacity"])
    rows = rows[["station_id", "ts", "bikes", "docks", "target"]].astype(
        {"station_id": "int64", "bikes": "int32", "docks": "int32", "target": "int32"}
    )
    cut = pd.Timestamp("2026-10-16 22:00", tz="UTC")
    train = rows[rows["ts"] < cut - pd.Timedelta(hours=1)]
    evaluation = rows[rows["ts"] >= cut]
    target = tmp_path / "t1"
    target.mkdir()
    train.to_parquet(target / "train.parquet", index=False)
    evaluation.to_parquet(target / "eval.parquet", index=False)
    meta = {
        "version": "t1",
        "slot_minutes": 15,
        "horizon_minutes": 60,
        "train_days": ["2026-10-05", "2026-10-16"],
        "eval_days": ["2026-10-17", "2026-10-19"],
        "rows": {"train": len(train), "eval": len(evaluation)},
    }
    (target / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    return target


@pytest.fixture
def small_limits(monkeypatch):
    monkeypatch.setattr(contract, "MIN_ROWS", {"train": 1, "eval": 1})
    monkeypatch.setattr(contract, "MIN_STATIONS", 1)


@pytest.fixture
def params():
    loaded = load_params()
    loaded["model"]["max_iter"] = 30
    return loaded


def test_committed_params_are_the_tuned_configuration():
    params = load_params()

    assert params["model"]["loss"] == "absolute_error"
    assert params["profile"] == {"leave_one_day_out": True, "shrinkage": 20}


def test_committed_params_have_every_setting():
    assert set(flat_params(load_params())) == {
        "model.loss",
        "model.max_iter",
        "model.learning_rate",
        "profile.leave_one_day_out",
        "profile.shrinkage",
        "seed",
        "features",
    }


def test_training_learns_the_pattern_and_beats_no_change(small_limits, params, tmp_path):
    model, result = train_on(dataset(tmp_path), params)

    assert result.metrics["mae"] < result.metrics["naive_mae"]
    assert result.metrics["gain_over_naive"] > 0.3
    assert 0 <= result.metrics["within_2_bikes"] <= 1
    assert model.station_ids == {1001, 1002, 1003, 1004, 1005}


def test_training_is_reproducible(small_limits, params, tmp_path):
    path = dataset(tmp_path)

    first, second = train_on(path, params)[1], train_on(path, params)[1]

    assert first.metrics == second.metrics


@pytest.mark.parametrize("loss", ["squared_error", "absolute_error"])
@pytest.mark.parametrize("leave_one_day_out", [False, True])
def test_every_supported_configuration_trains(
    small_limits, params, tmp_path, loss, leave_one_day_out
):
    params = copy.deepcopy(params)
    params["model"]["loss"] = loss
    params["profile"] = {"leave_one_day_out": leave_one_day_out, "shrinkage": 20}

    _, result = train_on(dataset(tmp_path), params)

    assert result.metrics["mae"] < result.metrics["naive_mae"]


def test_training_refuses_a_dataset_that_breaks_the_contract(small_limits, params, tmp_path):
    path = dataset(tmp_path)
    train = pd.read_parquet(path / "train.parquet")
    train.loc[0, "bikes"] = -5
    train.to_parquet(path / "train.parquet", index=False)

    with pytest.raises(contract.ContractError, match="bikes outside"):
        train_on(path, params)


def test_hold_out_rows_do_not_influence_the_profiles(small_limits, params, tmp_path):
    path = dataset(tmp_path)
    before = fit(pd.read_parquet(path / "train.parquet"), params).flow

    evaluation = pd.read_parquet(path / "eval.parquet")
    evaluation["target"] = 0
    evaluation.to_parquet(path / "eval.parquet", index=False)
    after = fit(pd.read_parquet(path / "train.parquet"), params).flow

    pd.testing.assert_series_equal(before, after)


def profile_rows() -> pd.DataFrame:
    """One station, same hour, on three weekdays, with changes -3, -1 and +4."""
    frame = add_time_columns(
        pd.DataFrame(
            {
                "station_id": 1,
                "bikes": 10,
                "docks": 10,
                "ts": [
                    "2026-10-12T07:00:00+00:00",
                    "2026-10-13T07:00:00+00:00",
                    "2026-10-14T07:00:00+00:00",
                ],
            }
        )
    )
    frame["change"] = [-3.0, -1.0, 4.0]
    return frame


def test_shrinkage_pulls_a_rarely_seen_profile_towards_zero():
    plain, _ = fit_profiles(profile_rows())
    shrunk, _ = fit_profiles(profile_rows(), shrinkage=3)

    assert plain.iloc[0] == 0.0
    plain_negative, _ = fit_profiles(profile_rows().iloc[:2])
    shrunk_negative, _ = fit_profiles(profile_rows().iloc[:2], shrinkage=2)
    assert plain_negative.iloc[0] == -2.0
    assert shrunk_negative.iloc[0] == -1.0
    assert shrunk.iloc[0] == 0.0


def test_leave_one_day_out_excludes_the_rows_own_day():
    flow = leave_one_day_out_flow(profile_rows())

    assert flow.tolist() == [1.5, 0.5, -2.0]


def test_leave_one_day_out_is_missing_when_no_other_day_exists():
    flow = leave_one_day_out_flow(profile_rows().iloc[:1])

    assert flow.isna().all()


def test_evaluate_reports_errors_against_the_target():
    class Constant:
        def predict(self, rows):
            return np.full(len(rows), 7.0)

    rows = pd.DataFrame(
        {
            "station_id": 1,
            "bikes": [5, 9],
            "docks": 10,
            "ts": "2026-10-12T07:00:00+00:00",
            "target": [7, 3],
        }
    )

    result = evaluate(Constant(), rows)

    assert result.metrics["mae"] == 2.0
    assert result.metrics["naive_mae"] == 4.0
    assert result.metrics["gain_over_naive"] == 0.5
    assert result.rows["error"].tolist() == [0.0, 4.0]


def test_dvc_hash_is_read_from_the_pointer(tmp_path):
    (tmp_path / "v9").mkdir()
    (tmp_path / "v9.dvc").write_text("outs:\n- md5: abc123.dir\n  path: v9\n", encoding="utf-8")

    assert dvc_hash(tmp_path / "v9") == "abc123.dir"
    assert dvc_hash(tmp_path / "other") == "untracked"


def test_run_logs_everything_the_assignment_requires(small_limits, params, tmp_path):
    path = dataset(tmp_path)
    (tmp_path / "t1.dvc").write_text("outs:\n- md5: abc123.dir\n  path: t1\n", encoding="utf-8")
    uri = (tmp_path / "mlruns").as_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)
    model, result = train_on(path, params)

    run_id = log_run(model, result, params, path, "test-run", {"decision": "promoted"})

    run = mlflow.get_run(run_id)
    assert len(run.data.tags["git_sha"]) == 40
    assert run.data.tags["dataset_version"] == "t1"
    assert run.data.tags["dvc_md5"] == "abc123.dir"
    assert run.data.tags["decision"] == "promoted"
    assert run.data.params["model.loss"] == params["model"]["loss"]
    assert run.data.params["profile.leave_one_day_out"] == str(
        params["profile"]["leave_one_day_out"]
    )
    assert run.data.params["profile.shrinkage"] == str(params["profile"]["shrinkage"])
    assert {"mae", "rmse", "naive_mae", "gain_over_naive"} <= set(run.data.metrics)
    client = mlflow.tracking.MlflowClient()
    names = {item.path for item in client.list_artifacts(run_id)}
    assert {"evaluation", "dataset", "model", "params.yaml"} <= names
    evidence = {item.path for item in client.list_artifacts(run_id, "evaluation")}
    assert evidence == {
        "evaluation/residuals.png",
        "evaluation/error_by_hour.png",
        "evaluation/station_errors.csv",
        "evaluation/metrics.json",
    }
    loaded = mlflow.pyfunc.load_model(f"runs:/{run_id}/model")
    assert loaded.metadata.metadata["dataset_version"] == "t1"
    assert 0 <= loaded.predict(pd.read_parquet(path / "eval.parquet").head(1))[0] <= 60
