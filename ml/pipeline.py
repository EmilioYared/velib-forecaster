"""Continuous training for one dataset version.

    python -m ml.pipeline data/v1 --model-name velib-forecaster

1. Validate the data contract. A violation stops here, before anything is trained or changed.
2. Score the current champion on this version's hold-out and apply the retraining rule.
3. Train a candidate and compare it with the champion on the same hold-out rows.
4. Promote the candidate if it passes the gates. Otherwise keep the champion and say why.

Every run writes `decision.json` and logs the decision and registry versions to MLflow.
Exit codes: 0 finished (promoted or retained), 2 data contract violation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import mlflow
import pandas as pd

from ml import policy
from ml.contract import ContractError, validate
from ml.registry import Registry
from ml.train import (
    EXPERIMENT,
    dvc_hash,
    evaluate,
    fit,
    git_sha,
    load_params,
    log_run,
)


def log_decision_only(decision: dict[str, Any], run_name: str) -> str:
    """A run with no new model: the champion was kept without training."""
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tags(decision_tags(decision))
        if decision["champion_before"]["mae"] is not None:
            mlflow.log_metric("champion_mae", decision["champion_before"]["mae"])
        mlflow.log_dict(decision, "decision.json")
        return str(run.info.run_id)


def decision_tags(decision: dict[str, Any]) -> dict[str, str]:
    return {
        "pipeline": "continuous-training",
        "git_sha": decision["git_sha"],
        "dataset_version": decision["dataset_version"],
        "dvc_md5": decision["dvc_md5"],
        "model_name": decision["model_name"],
        "retrained": str(decision["retrained"]).lower(),
        "retrain_reason": decision["retrain_reason"],
        "decision": decision["outcome"],
        "decision_reason": decision["reason"],
        "champion_before": str(decision["champion_before"]["version"]),
        "champion_after": str(decision["champion_after"]),
        "registered_version": str(decision["registered_version"]),
    }


def run(dataset_dir: Path, registry: Registry, params: dict[str, Any]) -> dict[str, Any]:
    validate(dataset_dir)
    meta = json.loads((dataset_dir / "meta.json").read_text(encoding="utf-8"))
    version = meta["version"]
    evaluation = pd.read_parquet(dataset_dir / "eval.parquet")

    champion = registry.champion()
    champion_mae = None
    if champion is not None:
        champion_mae = evaluate(registry.load(champion.version), evaluation).metrics["mae"]

    retrain, retrain_reason = policy.should_retrain(
        has_champion=champion is not None,
        champion_dataset_version=champion.dataset_version if champion else None,
        dataset_version=version,
        champion_mae_now=champion_mae,
        champion_mae_at_approval=champion.mae_at_approval if champion else None,
    )
    decision: dict[str, Any] = {
        "dataset_version": version,
        "dvc_md5": dvc_hash(dataset_dir),
        "git_sha": git_sha(),
        "model_name": registry.model_name,
        "metric": policy.PRIMARY_METRIC,
        "lower_is_better": policy.LOWER_IS_BETTER,
        "retrained": retrain,
        "retrain_reason": retrain_reason,
        "champion_before": {
            "version": champion.version if champion else None,
            "mae": champion_mae,
            "dataset_version": champion.dataset_version if champion else None,
        },
        "candidate": None,
        "gates": None,
        "registered_version": None,
        "champion_after": champion.version if champion else None,
    }

    if not retrain:
        decision.update(
            outcome="retained", promoted=False, reason=f"no retraining: {retrain_reason}"
        )
        decision["run_id"] = log_decision_only(decision, f"ct-{version}-retained")
        return decision

    model = fit(pd.read_parquet(dataset_dir / "train.parquet"), params)
    result = evaluate(model, evaluation)
    gates = policy.decide(result.metrics["mae"], result.metrics["naive_mae"], champion_mae)
    decision.update(
        outcome="promoted" if gates.promote else ("retained" if gates.passes_floor else "rejected"),
        promoted=gates.promote,
        reason=gates.reason,
        candidate={"metrics": result.metrics},
        gates=gates.to_dict(),
    )

    run_name = f"ct-{version}-{decision['outcome']}"
    run_id = log_run(model, result, params, dataset_dir, run_name)
    decision["run_id"] = run_id
    decision["candidate"]["run_id"] = run_id

    if gates.promote:
        registered = registry.register(
            run_id, {"dataset_version": version, "git_sha": decision["git_sha"]}
        )
        registry.promote(registered.version, result.metrics["mae"], gates.reason)
        decision["registered_version"] = registered.version
        decision["champion_after"] = registered.version

    client = mlflow.tracking.MlflowClient()
    for key, value in decision_tags(decision).items():
        client.set_tag(run_id, key, value)
    if champion_mae is not None:
        client.log_metric(run_id, "champion_mae", champion_mae)
    client.log_dict(run_id, decision, "decision.json")
    return decision


def summary(decision: dict[str, Any]) -> str:
    before, candidate = decision["champion_before"], decision["candidate"]
    lines = [
        f"## Continuous training: {decision['dataset_version']} on `{decision['model_name']}`",
        "",
        f"**Outcome: {decision['outcome']}.** {decision['reason']}",
        "",
        "| | |",
        "|---|---|",
        f"| Dataset | {decision['dataset_version']} (DVC `{decision['dvc_md5']}`) |",
        f"| Commit | `{decision['git_sha'][:7]}` |",
        f"| Retraining | {'yes' if decision['retrained'] else 'no'}: "
        f"{decision['retrain_reason']} |",
        f"| Champion before | version {before['version']}, "
        f"MAE on this hold-out {fmt(before['mae'])} |",
    ]
    if candidate:
        metrics = candidate["metrics"]
        lines += [
            f"| Candidate | MAE {fmt(metrics['mae'])}, naive {fmt(metrics['naive_mae'])}, "
            f"floor {fmt(decision['gates']['floor'])} |",
            f"| Registered version | {decision['registered_version']} |",
        ]
    lines += [
        f"| Champion after | version {decision['champion_after']} |",
        f"| MLflow run | `{decision['run_id']}` |",
    ]
    return "\n".join(lines) + "\n"


def fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset_dir", type=Path)
    parser.add_argument("--model-name", default="velib-forecaster")
    parser.add_argument("--decision-file", type=Path, default=Path("decision.json"))
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    try:
        decision = run(args.dataset_dir, Registry(args.model_name), load_params())
    except ContractError as error:
        print(f"DATA CONTRACT VIOLATION, nothing was trained or changed: {error}", file=sys.stderr)
        return 2
    args.decision_file.write_text(json.dumps(decision, indent=2) + "\n", encoding="utf-8")
    print(summary(decision))
    return 0


if __name__ == "__main__":
    sys.exit(main())
