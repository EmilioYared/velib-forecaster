"""The MLflow Model Registry as the pipeline uses it: one model name, one `champion` alias.

A version is **approved** once it has passed the gates and been made champion. Rollback is only
allowed to an approved version.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import mlflow
import mlflow.pyfunc
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

ALIAS = "champion"
CHALLENGER_ALIAS = "challenger"


class RegistryError(RuntimeError):
    """The requested registry change is not allowed. Nothing was changed."""


@dataclass(frozen=True)
class Version:
    version: str
    run_id: str | None
    tags: dict[str, str]

    @property
    def approved(self) -> bool:
        return self.tags.get("approved") == "true"

    @property
    def dataset_version(self) -> str | None:
        return self.tags.get("dataset_version")

    @property
    def mae_at_approval(self) -> float | None:
        value = self.tags.get("mae_at_approval")
        return float(value) if value is not None else None


class Registry:
    def __init__(self, model_name: str, tracking_uri: str | None = None) -> None:
        self.model_name = model_name
        if tracking_uri:
            mlflow.set_tracking_uri(tracking_uri)
            mlflow.set_registry_uri(tracking_uri)
        self._client = MlflowClient()

    @staticmethod
    def _wrap(raw: Any) -> Version:
        return Version(str(raw.version), raw.run_id, dict(raw.tags or {}))

    def champion(self) -> Version | None:
        """The version behind the alias, or None before the first release."""
        try:
            return self._wrap(self._client.get_model_version_by_alias(self.model_name, ALIAS))
        except MlflowException:
            return None

    def get(self, version: str) -> Version:
        try:
            return self._wrap(self._client.get_model_version(self.model_name, str(version)))
        except MlflowException as exc:
            raise RegistryError(f"{self.model_name} has no version {version}") from exc

    def versions(self) -> list[Version]:
        found = self._client.search_model_versions(f"name='{self.model_name}'")
        return sorted((self._wrap(item) for item in found), key=lambda item: int(item.version))

    def load(self, version: str) -> Any:
        return mlflow.pyfunc.load_model(f"models:/{self.model_name}/{version}")

    def register(self, run_id: str, tags: dict[str, str]) -> Version:
        """Register the model logged by a run as a new version. It is not champion yet."""
        created = mlflow.register_model(f"runs:/{run_id}/model", self.model_name)
        for key, value in tags.items():
            self._client.set_model_version_tag(self.model_name, created.version, key, value)
        return self.get(str(created.version))

    def promote(self, version: str, mae: float, reason: str) -> Version:
        """Mark the version approved and move the champion alias to it."""
        previous = self.champion()
        stamps = {
            "approved": "true",
            "approved_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "mae_at_approval": f"{mae:.6f}",
            "approval_reason": reason,
            "previous_champion": previous.version if previous else "none",
        }
        for key, value in stamps.items():
            self._client.set_model_version_tag(self.model_name, str(version), key, value)
        self._client.set_registered_model_alias(self.model_name, ALIAS, str(version))
        return self.get(version)

    def set_challenger(self, version: str) -> Version:
        """Point the challenger alias at a version. The app then scores it in shadow mode."""
        target = self.get(version)
        champion = self.champion()
        if champion is not None and champion.version == target.version:
            raise RegistryError(f"version {version} is the champion, it cannot shadow itself")
        self._client.set_registered_model_alias(self.model_name, CHALLENGER_ALIAS, target.version)
        return target

    def challenger(self) -> Version | None:
        try:
            found = self._client.get_model_version_by_alias(self.model_name, CHALLENGER_ALIAS)
        except MlflowException:
            return None
        return self._wrap(found)

    def clear_challenger(self) -> None:
        if self.challenger() is not None:
            self._client.delete_registered_model_alias(self.model_name, CHALLENGER_ALIAS)

    def rollback(self, version: str) -> tuple[Version | None, Version]:
        """Move the alias back to a previously approved version. Returns (before, after)."""
        target = self.get(version)
        if not target.approved:
            raise RegistryError(
                f"version {version} was never approved, so it cannot become champion by rollback"
            )
        before = self.champion()
        if before is not None and before.version == target.version:
            raise RegistryError(f"version {version} is already the champion")
        self._client.set_registered_model_alias(self.model_name, ALIAS, target.version)
        self._client.set_model_version_tag(
            self.model_name,
            target.version,
            "restored_at",
            datetime.now(UTC).isoformat(timespec="seconds"),
        )
        return before, self.get(version)
