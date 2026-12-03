"""Small facts recorded with every MLflow run. No heavy imports, so light jobs can use it."""

from __future__ import annotations

import subprocess

EXPERIMENT = "velib-forecaster"


def git_sha() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
