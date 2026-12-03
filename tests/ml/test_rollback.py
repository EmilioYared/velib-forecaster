"""The rollback command and the script that refreshes the live app."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import pytest

from ml import contract, pipeline, policy
from ml import rollback as rollback_module
from ml.registry import Registry
from ml.train import load_params
from scripts import refresh_model
from tests.ml.test_pipeline import version_of
from tests.ml.test_train import dataset

MODEL = "velib-forecaster-test"


@pytest.fixture
def registry(tmp_path: Path, monkeypatch) -> Registry:
    """A registry with version 1 and version 2 approved, version 2 champion."""
    monkeypatch.setattr(contract, "MIN_ROWS", {"train": 1, "eval": 1})
    monkeypatch.setattr(contract, "MIN_STATIONS", 1)
    registry = Registry(MODEL, tracking_uri=(tmp_path / "mlruns").as_uri())
    params = load_params()
    params["model"]["max_iter"] = 30
    v1 = dataset(tmp_path)
    pipeline.run(v1, registry, params)
    monkeypatch.setattr(policy, "MIN_IMPROVEMENT", -1.0)
    pipeline.run(version_of(v1, "t2"), registry, params)
    assert registry.champion().version == "2"
    return registry


def run_cli(monkeypatch, tmp_path: Path, *args: str) -> int:
    record = tmp_path / "rollback.json"
    argv = ["rollback", *args, "--model-name", MODEL, "--record-file", str(record)]
    monkeypatch.setattr("sys.argv", argv)
    return rollback_module.main()


def test_rollback_moves_the_alias_and_records_it(registry, monkeypatch, tmp_path, capsys):
    code = run_cli(monkeypatch, tmp_path, "1", "--reason", "version 2 misbehaves")

    assert code == 0
    assert registry.champion().version == "1"
    record = json.loads((tmp_path / "rollback.json").read_text(encoding="utf-8"))
    assert (record["champion_before"], record["champion_after"]) == ("2", "1")
    assert record["reason"] == "version 2 misbehaves"
    run = mlflow.get_run(record["run_id"])
    assert run.data.tags["pipeline"] == "rollback"
    assert run.data.tags["champion_before"] == "2"
    assert run.data.tags["champion_after"] == "1"
    assert "moved from version 2 to version 1" in capsys.readouterr().out


def test_rollback_to_a_missing_version_changes_nothing(registry, monkeypatch, tmp_path, capsys):
    code = run_cli(monkeypatch, tmp_path, "99")

    assert code == 1
    assert registry.champion().version == "2"
    assert not (tmp_path / "rollback.json").exists()
    error = capsys.readouterr().err
    assert "ROLLBACK REFUSED" in error
    assert "champion is still version 2" in error


def test_rollback_to_the_current_champion_is_refused(registry, monkeypatch, tmp_path):
    assert run_cli(monkeypatch, tmp_path, "2") == 1
    assert registry.champion().version == "2"


def test_rollback_can_be_undone(registry, monkeypatch, tmp_path):
    assert run_cli(monkeypatch, tmp_path, "1") == 0
    assert run_cli(monkeypatch, tmp_path, "2") == 0
    assert registry.champion().version == "2"


class TestRefresh:
    def answers(self, monkeypatch, *responses):
        calls = iter(responses)

        def fake(base, token, timeout=120):
            item = next(calls)
            if isinstance(item, Exception):
                raise item
            return item

        monkeypatch.setattr(refresh_model, "reload_once", fake)
        monkeypatch.setattr(refresh_model.time, "sleep", lambda seconds: None)

    def test_expected_version_is_a_success(self, monkeypatch, capsys):
        body = {"status": "reloaded", "previous_version": "1", "model_version": "2"}
        self.answers(monkeypatch, (200, body))

        assert refresh_model.refresh("https://app", "token", "2", 30) == 0
        assert "version 1 -> 2" in capsys.readouterr().out

    def test_another_version_is_a_failure(self, monkeypatch):
        body = {"status": "reloaded", "previous_version": "1", "model_version": "1"}
        self.answers(monkeypatch, (200, body))

        assert refresh_model.refresh("https://app", "token", "2", 30) == 1

    def test_failed_reload_reports_the_version_still_serving(self, monkeypatch, capsys):
        body = {
            "status": "reload_failed",
            "reason": "registry unreachable",
            "previous_version": "1",
            "model_version": "1",
        }
        self.answers(monkeypatch, (502, body))

        assert refresh_model.refresh("https://app", "token", "2", 30) == 1
        output = capsys.readouterr().out
        assert "keeps serving version 1" in output
        assert "registry unreachable" in output

    def test_a_sleeping_service_is_retried(self, monkeypatch):
        body = {"status": "reloaded", "previous_version": "1", "model_version": "2"}
        self.answers(
            monkeypatch, ConnectionError("refused"), (502, "Bad Gateway"), (503, ""), (200, body)
        )

        assert refresh_model.refresh("https://app", "token", "2", 30) == 0

    @pytest.mark.parametrize("status", [401, 403])
    def test_a_refused_token_is_not_retried(self, monkeypatch, status):
        self.answers(monkeypatch, (status, {"detail": "invalid admin token"}))

        assert refresh_model.refresh("https://app", "token", "2", 30) == 1

    def test_missing_token_fails_before_any_request(self, monkeypatch, capsys):
        monkeypatch.delenv("ADMIN_TOKEN", raising=False)
        monkeypatch.setattr("sys.argv", ["refresh", "https://app", "--expect-version", "2"])

        assert refresh_model.main() == 1
        assert "ADMIN_TOKEN is not set" in capsys.readouterr().out
