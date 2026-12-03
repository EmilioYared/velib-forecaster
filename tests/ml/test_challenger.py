"""The challenger alias: which version the app scores in shadow mode."""

from __future__ import annotations

import pytest

from ml import challenger as challenger_module
from ml.registry import RegistryError
from tests.ml.test_rollback import MODEL, registry  # noqa: F401


def test_no_challenger_by_default(registry):  # noqa: F811
    assert registry.challenger() is None


def test_the_previous_version_can_shadow_the_champion(registry):  # noqa: F811
    registry.set_challenger("1")

    assert registry.challenger().version == "1"
    assert registry.champion().version == "2"


def test_the_champion_cannot_shadow_itself(registry):  # noqa: F811
    with pytest.raises(RegistryError, match="cannot shadow itself"):
        registry.set_challenger("2")

    assert registry.challenger() is None


def test_a_missing_version_is_refused(registry):  # noqa: F811
    with pytest.raises(RegistryError, match="has no version 99"):
        registry.set_challenger("99")


def test_clearing_removes_the_alias_and_is_safe_twice(registry):  # noqa: F811
    registry.set_challenger("1")
    registry.clear_challenger()
    registry.clear_challenger()

    assert registry.challenger() is None
    assert registry.champion().version == "2"


def test_command_line(registry, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setattr("sys.argv", ["challenger", "set", "1", "--model-name", MODEL])
    assert challenger_module.main() == 0
    assert "champion version 2, challenger version 1" in capsys.readouterr().out

    monkeypatch.setattr("sys.argv", ["challenger", "set", "2", "--model-name", MODEL])
    assert challenger_module.main() == 1
    assert "REFUSED" in capsys.readouterr().err

    monkeypatch.setattr("sys.argv", ["challenger", "clear", "--model-name", MODEL])
    assert challenger_module.main() == 0
    assert "challenger version none" in capsys.readouterr().out
