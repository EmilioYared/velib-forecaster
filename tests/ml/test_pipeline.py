"""Continuous training against a file-based test registry: first release, promotion,
retained champion, rejected candidate, contract failure and rollback."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import pandas as pd
import pytest

from ml import contract, pipeline, policy
from ml.registry import Registry, RegistryError
from ml.train import load_params
from tests.ml.test_train import dataset

MODEL = "velib-forecaster-test"


@pytest.fixture(autouse=True)
def small_limits(monkeypatch):
    monkeypatch.setattr(contract, "MIN_ROWS", {"train": 1, "eval": 1})
    monkeypatch.setattr(contract, "MIN_STATIONS", 1)


@pytest.fixture
def registry(tmp_path: Path) -> Registry:
    return Registry(MODEL, tracking_uri=(tmp_path / "mlruns").as_uri())


@pytest.fixture
def params():
    loaded = load_params()
    loaded["model"]["max_iter"] = 30
    return loaded


def version_of(path: Path, name: str) -> Path:
    """The same data published as another dataset version."""
    target = path.parent / name
    target.mkdir()
    for file in ("train.parquet", "eval.parquet"):
        (target / file).write_bytes((path / file).read_bytes())
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    (target / "meta.json").write_text(json.dumps({**meta, "version": name}), encoding="utf-8")
    return target


@pytest.fixture
def v1(tmp_path: Path) -> Path:
    return dataset(tmp_path)


class TestFirstRelease:
    def test_baseline_becomes_the_first_champion(self, registry, params, v1):
        decision = pipeline.run(v1, registry, params)

        assert decision["outcome"] == "promoted"
        assert decision["retrained"] is True
        assert "no champion yet" in decision["retrain_reason"]
        assert decision["champion_before"]["version"] is None
        assert decision["registered_version"] == decision["champion_after"] == "1"
        champion = registry.champion()
        assert champion.version == "1"
        assert champion.approved
        assert champion.dataset_version == "t1"
        assert champion.mae_at_approval == pytest.approx(decision["candidate"]["metrics"]["mae"])
        assert champion.tags["previous_champion"] == "none"

    def test_decision_and_versions_are_logged_to_mlflow(self, registry, params, v1):
        decision = pipeline.run(v1, registry, params)

        run = mlflow.get_run(decision["run_id"])
        assert run.data.tags["decision"] == "promoted"
        assert run.data.tags["retrained"] == "true"
        assert run.data.tags["champion_before"] == "None"
        assert run.data.tags["champion_after"] == "1"
        assert run.data.tags["registered_version"] == "1"
        assert run.data.tags["dataset_version"] == "t1"
        assert len(run.data.tags["git_sha"]) == 40
        artifacts = {
            item.path for item in mlflow.tracking.MlflowClient().list_artifacts(run.info.run_id)
        }
        assert "decision.json" in artifacts

    def test_candidate_below_the_floor_leaves_no_champion(self, registry, params, v1, monkeypatch):
        monkeypatch.setattr(policy, "MIN_GAIN_OVER_NAIVE", 0.99)

        decision = pipeline.run(v1, registry, params)

        assert decision["outcome"] == "rejected"
        assert "quality floor not met" in decision["reason"]
        assert decision["registered_version"] is None
        assert registry.champion() is None
        assert registry.versions() == []
        assert mlflow.get_run(decision["run_id"]).data.tags["decision"] == "rejected"


class TestWithAChampion:
    @pytest.fixture
    def released(self, registry, params, v1):
        pipeline.run(v1, registry, params)
        return v1

    def test_same_version_again_keeps_the_champion_without_training(
        self, registry, params, released
    ):
        decision = pipeline.run(released, registry, params)

        assert decision["outcome"] == "retained"
        assert decision["retrained"] is False
        assert decision["candidate"] is None
        assert decision["champion_before"]["version"] == decision["champion_after"] == "1"
        assert decision["champion_before"]["mae"] is not None
        assert len(registry.versions()) == 1
        assert mlflow.get_run(decision["run_id"]).data.tags["decision"] == "retained"

    def test_new_version_without_a_clear_gain_keeps_the_champion(self, registry, params, released):
        decision = pipeline.run(version_of(released, "t2"), registry, params)

        assert decision["retrained"] is True
        assert "new dataset version t2" in decision["retrain_reason"]
        assert decision["outcome"] == "retained"
        assert decision["gates"]["passes_floor"] is True
        assert decision["gates"]["passes_improvement"] is False
        assert registry.champion().version == "1"
        assert len(registry.versions()) == 1

    def test_new_version_with_a_clear_gain_is_promoted(
        self, registry, params, released, monkeypatch
    ):
        monkeypatch.setattr(policy, "MIN_IMPROVEMENT", -1.0)

        decision = pipeline.run(version_of(released, "t2"), registry, params)

        assert decision["outcome"] == "promoted"
        assert decision["champion_before"]["version"] == "1"
        assert decision["champion_after"] == decision["registered_version"] == "2"
        champion = registry.champion()
        assert champion.version == "2"
        assert champion.dataset_version == "t2"
        assert champion.tags["previous_champion"] == "1"
        assert registry.get("1").approved

    def test_candidate_below_the_floor_keeps_the_champion(
        self, registry, params, released, monkeypatch
    ):
        monkeypatch.setattr(policy, "MIN_GAIN_OVER_NAIVE", 0.99)

        decision = pipeline.run(version_of(released, "t2"), registry, params)

        assert decision["outcome"] == "rejected"
        assert registry.champion().version == "1"
        assert len(registry.versions()) == 1

    def test_champion_and_candidate_are_scored_on_the_same_rows(self, registry, params, released):
        decision = pipeline.run(version_of(released, "t2"), registry, params)

        champion_alone = pipeline.evaluate(
            registry.load("1"), pd.read_parquet(released / "eval.parquet")
        ).metrics
        assert decision["champion_before"]["mae"] == pytest.approx(champion_alone["mae"])
        assert decision["candidate"]["metrics"]["eval_rows"] == champion_alone["eval_rows"]

    def test_contract_violation_changes_nothing(self, registry, params, released):
        broken = version_of(released, "t2")
        train = pd.read_parquet(broken / "train.parquet")
        train.loc[0, "target"] = 9999
        train.to_parquet(broken / "train.parquet", index=False)
        runs_before = len(mlflow.search_runs(search_all_experiments=True))

        with pytest.raises(contract.ContractError, match="target outside"):
            pipeline.run(broken, registry, params)

        assert registry.champion().version == "1"
        assert len(registry.versions()) == 1
        assert len(mlflow.search_runs(search_all_experiments=True)) == runs_before


class TestRollback:
    @pytest.fixture
    def two_approved(self, registry, params, v1, monkeypatch):
        pipeline.run(v1, registry, params)
        monkeypatch.setattr(policy, "MIN_IMPROVEMENT", -1.0)
        pipeline.run(version_of(v1, "t2"), registry, params)
        assert registry.champion().version == "2"

    def test_rollback_restores_a_previously_approved_version(self, registry, two_approved):
        before, after = registry.rollback("1")

        assert (before.version, after.version) == ("2", "1")
        assert registry.champion().version == "1"
        assert "restored_at" in after.tags

    def test_rollback_to_a_missing_version_fails_and_keeps_the_champion(
        self, registry, two_approved
    ):
        with pytest.raises(RegistryError, match="has no version 99"):
            registry.rollback("99")

        assert registry.champion().version == "2"

    def test_rollback_to_the_current_champion_is_refused(self, registry, two_approved):
        with pytest.raises(RegistryError, match="already the champion"):
            registry.rollback("2")

    def test_rollback_to_a_version_that_was_never_approved_is_refused(self, registry, two_approved):
        run_id = mlflow.search_runs(search_all_experiments=True).iloc[0]["run_id"]
        unapproved = registry.register(run_id, {"dataset_version": "t2"})

        with pytest.raises(RegistryError, match="never approved"):
            registry.rollback(unapproved.version)

        assert registry.champion().version == "2"


def test_command_line_stops_with_code_2_on_a_contract_violation(tmp_path, monkeypatch, capsys):
    path = dataset(tmp_path)
    (path / "eval.parquet").unlink()
    mlflow.set_tracking_uri((tmp_path / "mlruns").as_uri())
    monkeypatch.setattr("sys.argv", ["pipeline", str(path), "--model-name", MODEL])

    assert pipeline.main() == 2
    assert "nothing was trained or changed" in capsys.readouterr().err


def test_summary_states_the_outcome(registry, params, v1):
    text = pipeline.summary(pipeline.run(v1, registry, params))

    assert "**Outcome: promoted.**" in text
    assert "| Champion after | version 1 |" in text
