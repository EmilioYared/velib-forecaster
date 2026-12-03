"""All configuration comes from the environment. A missing required value stops start-up."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_GBFS_BASE_URL = "https://velib-metropole-opendata.smovengo.cloud/opendata/Velib_Metropole"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", extra="ignore", protected_namespaces=())

    model_source: Literal["registry", "local"] = "registry"
    model_name: str = "velib-forecaster"
    model_alias: str = "champion"
    mlflow_tracking_uri: str | None = None
    model_path: Path | None = None
    model_retry_seconds: float = Field(default=30, gt=0)

    gbfs_base_url: str = DEFAULT_GBFS_BASE_URL
    live_cache_seconds: float = Field(default=60, ge=0)

    # Shared secret for POST /admin/reload. The endpoint is disabled when it is not set.
    admin_token: SecretStr | None = None
    # Identifies the build that is running. Set in the image, shown by /health.
    app_revision: str = "dev"

    # Live accuracy: read-only access to the collector's snapshots. Disabled when unset.
    azure_storage_account: str | None = None
    azure_storage_container: str | None = None
    azure_storage_sas_token: SecretStr | None = None
    accuracy_interval_seconds: float = Field(default=600, gt=0)

    log_level: str = "INFO"
    # Alert drills only: lets a request ask for a failure with the X-Simulate-Failure header.
    # Never enabled in production.
    fault_injection: bool = False

    @field_validator("admin_token", "azure_storage_sas_token", mode="before")
    @classmethod
    def _empty_token_means_disabled(cls, value: object) -> object:
        """An empty or blank secret must never count as a configured one."""
        if value is None:
            return None
        text = value.get_secret_value() if isinstance(value, SecretStr) else str(value)
        return text if text.strip() else None

    @model_validator(mode="after")
    def _require_the_source_settings(self) -> Settings:
        if self.model_source == "registry" and not self.mlflow_tracking_uri:
            raise ValueError("MLFLOW_TRACKING_URI is required when MODEL_SOURCE=registry")
        if self.model_source == "local" and self.model_path is None:
            raise ValueError("MODEL_PATH is required when MODEL_SOURCE=local")
        return self
