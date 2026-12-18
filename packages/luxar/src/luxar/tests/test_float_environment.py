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


@pytest.mark.parametrize(
    ("body", "message"),
    [
        (
            "import torch\ndef test_leak():\n    assert torch.set_flush_denormal(True)\n",
            "FTZ/DAZ enabled by test_probe.py",
        ),
        (
            "import torch\ntorch.set_flush_denormal(True)\n"
            "def test_leak():\n    assert True\n",
            "FTZ/DAZ already enabled before test_probe.py",
        ),
    ],
)
def test_ftz_guard_names_leaking_module(
    tmp_path: Path, body: str, message: str
) -> None:
    torch = pytest.importorskip("torch")
    try:
        supported = torch.set_flush_denormal(True)
    finally:
        torch.set_flush_denormal(False)
    if not supported:
        pytest.skip("host cannot toggle flush-to-zero")

    result = _run_guarded_module(tmp_path, body)
    assert result.returncode == 1, result.stdout + result.stderr
    assert message in result.stdout
