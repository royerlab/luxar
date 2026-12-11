"""Regression tests for the shared Ruff settings fingerprint."""

from __future__ import annotations

import importlib.util
import subprocess
from pathlib import Path
from types import ModuleType

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[5]
BASE_SETTINGS = """Resolved settings for: "sample.py"
preview = disabled
linter.rules.enabled = [
\tblind-except (BLE001),
]
linter.rules.should_fix = [
\tblind-except (BLE001),
]
linter.preview = disabled
formatter.preview = disabled
analyze.preview = disabled
linter.mccabe.max_complexity = 10
"""


def _load_ratchet() -> ModuleType:
    script_path = PROJECT_ROOT / "scripts/ruff_ratchet.py"
    spec = importlib.util.spec_from_file_location("ruff_ratchet_test", script_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {script_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ratchet = _load_ratchet()


def _fingerprints_for(
    monkeypatch: pytest.MonkeyPatch, first: str, second: str
) -> tuple[str, str]:
    outputs = iter((first, second))

    def fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess([], 0, next(outputs), "")

    monkeypatch.setattr(ratchet.subprocess, "run", fake_run)
    return (
        ratchet.settings_fingerprint("sample.py", PROJECT_ROOT, ("BLE",)),
        ratchet.settings_fingerprint("sample.py", PROJECT_ROOT, ("BLE",)),
    )


def test_top_level_preview_echo_does_not_change_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    without_echo = BASE_SETTINGS.replace("preview = disabled\n", "", 1)
    first, second = _fingerprints_for(monkeypatch, without_echo, BASE_SETTINGS)
    assert first == second


def test_rule_display_rename_does_not_change_fingerprint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    renamed = BASE_SETTINGS.replace(
        "blind-except (BLE001)", "catch-exception-or-base-exception (BLE001)"
    )
    first, second = _fingerprints_for(monkeypatch, BASE_SETTINGS, renamed)
    assert first == second


@pytest.mark.parametrize(
    "changed",
    [
        BASE_SETTINGS.replace(
            "\tblind-except (BLE001),\n",
            "\tblind-except (BLE001),\n\tunused-import (F401),\n",
            1,
        ),
        BASE_SETTINGS.replace("\tblind-except (BLE001),\n", "", 1),
        BASE_SETTINGS.replace("(BLE001)", "(BLE002)"),
        BASE_SETTINGS.replace(
            "linter.mccabe.max_complexity = 10", "linter.mccabe.max_complexity = 11"
        ),
        BASE_SETTINGS.replace("linter.preview = disabled", "linter.preview = enabled"),
    ],
    ids=[
        "added-rule",
        "removed-rule",
        "same-length-code-swap",
        "substantive-setting",
        "component-preview",
    ],
)
def test_rule_or_substantive_setting_change_moves_fingerprint(
    monkeypatch: pytest.MonkeyPatch, changed: str
) -> None:
    first, second = _fingerprints_for(monkeypatch, BASE_SETTINGS, changed)
    assert first != second
