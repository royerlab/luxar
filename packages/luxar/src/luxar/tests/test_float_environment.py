"""Regression checks for the pytest worker's floating-point environment."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


def _run_guarded_module(tmp_path: Path, body: str) -> subprocess.CompletedProcess[str]:
    (tmp_path / "conftest.py").write_text(
        "from luxar.conftest import _guard_subnormal_arithmetic\n"
    )
    (tmp_path / "test_probe.py").write_text(body)
    env = os.environ.copy()
    env.pop("PYTEST_ADDOPTS", None)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "test_probe.py"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_ftz_guard_accepts_clean_module(tmp_path: Path) -> None:
    result = _run_guarded_module(tmp_path, "def test_clean():\n    assert 1 + 1 == 2\n")
    assert result.returncode == 0, result.stdout + result.stderr


def test_ftz_guard_names_leaking_module(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    if not torch.set_flush_denormal(True):
        pytest.skip("host cannot toggle flush-to-zero")
    torch.set_flush_denormal(False)

    result = _run_guarded_module(
        tmp_path,
        "import torch\ndef test_leak():\n    assert torch.set_flush_denormal(True)\n",
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "FTZ/DAZ enabled by test_probe.py" in result.stdout
