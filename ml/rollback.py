"""Move the champion alias back to a previously approved version.

    python -m ml.rollback 1 --model-name velib-forecaster

Refused, with nothing changed, when the version does not exist, was never approved, or is
already the champion. Exit codes: 0 rolled back, 1 refused.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import mlflow

from ml.registry import Registry, RegistryError
from ml.runinfo import EXPERIMENT, git_sha


def rollback(registry: Registry, version: str, reason: str) -> dict[str, Any]:
    before, after = registry.rollback(version)
    record: dict[str, Any] = {
        "action": "rollback",
        "model_name": registry.model_name,
        "champion_before": before.version if before else None,
        "champion_after": after.version,
        "dataset_version": after.dataset_version,
        "mae_at_approval": after.mae_at_approval,
        "reason": reason,
        "git_sha": git_sha(),
    }
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=f"rollback-to-v{after.version}") as run:
        mlflow.set_tags(
            {
                "pipeline": "rollback",
                "decision": "rolled_back",
                "decision_reason": reason,
                "model_name": registry.model_name,
                "champion_before": str(record["champion_before"]),
                "champion_after": after.version,
                "git_sha": record["git_sha"],
            }
        )
        mlflow.log_dict(record, "rollback.json")
        record["run_id"] = run.info.run_id
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("version")
    parser.add_argument("--model-name", default="velib-forecaster")
    parser.add_argument("--reason", default="manual rollback")
    parser.add_argument("--record-file", type=Path, default=Path("rollback.json"))
    args = parser.parse_args()
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")

    registry = Registry(args.model_name)
    try:
        record = rollback(registry, args.version, args.reason)
    except RegistryError as error:
        current = registry.champion()
        print(
            f"ROLLBACK REFUSED, champion is still version "
            f"{current.version if current else 'none'}: {error}",
            file=sys.stderr,
        )
        return 1
    args.record_file.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    print(
        f"champion of {record['model_name']} moved from version {record['champion_before']} "
        f"to version {record['champion_after']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
