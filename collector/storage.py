"""Minimal Azure Blob Storage client using a container SAS token.

Only the two operations the collector needs: upload one blob and list blob names.
"""

from __future__ import annotations

import os
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import requests

TIMEOUT_SECONDS = 30


class ConfigError(RuntimeError):
    """A required setting is missing."""


class StorageError(RuntimeError):
    """A storage request failed. The message never contains the URL, which carries the SAS token."""


def _request(method: str, url: str, **kwargs: object) -> requests.Response:
    try:
        response = requests.request(method, url, timeout=TIMEOUT_SECONDS, **kwargs)  # type: ignore[arg-type]
    except requests.RequestException as exc:
        raise StorageError(f"{method} failed: {type(exc).__name__}") from None
    if not response.ok:
        raise StorageError(f"{method} failed: HTTP {response.status_code}")
    return response


@dataclass(frozen=True)
class BlobContainer:
    account: str
    container: str
    sas_token: str

    @classmethod
    def from_env(cls) -> BlobContainer:
        """Read the settings from the environment and fail fast when one is missing."""
        names = ("AZURE_STORAGE_ACCOUNT", "AZURE_STORAGE_CONTAINER", "AZURE_STORAGE_SAS_TOKEN")
        values = {name: os.environ.get(name, "").strip() for name in names}
        missing = [name for name, value in values.items() if not value]
        if missing:
            raise ConfigError(f"missing environment variables: {', '.join(missing)}")
        return cls(
            account=values["AZURE_STORAGE_ACCOUNT"],
            container=values["AZURE_STORAGE_CONTAINER"],
            sas_token=values["AZURE_STORAGE_SAS_TOKEN"].lstrip("?"),
        )

    @property
    def base_url(self) -> str:
        return f"https://{self.account}.blob.core.windows.net/{self.container}"

    def upload(self, name: str, data: bytes, content_type: str) -> None:
        _request(
            "PUT",
            f"{self.base_url}/{name}?{self.sas_token}",
            data=data,
            headers={"x-ms-blob-type": "BlockBlob", "Content-Type": content_type},
        )

    def list_names(self, prefix: str) -> list[str]:
        names: list[str] = []
        marker = ""
        while True:
            response = _request(
                "GET",
                f"{self.base_url}?restype=container&comp=list&{self.sas_token}",
                params={"prefix": prefix, "marker": marker},
            )
            root = ET.fromstring(response.content)
            names.extend(node.text or "" for node in root.iter("Name"))
            marker = root.findtext("NextMarker") or ""
            if not marker:
                return names
