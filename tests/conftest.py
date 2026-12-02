from __future__ import annotations

from pathlib import Path

import pytest

from scripts.make_test_model import save_test_model


@pytest.fixture(scope="session")
def test_model_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The small synthetic model, saved once per test session."""
    return save_test_model(tmp_path_factory.mktemp("models") / "test-model")
