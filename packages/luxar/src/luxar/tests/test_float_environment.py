"""Regression checks for the pytest worker's floating-point environment."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest


def _run_guarded_modules(
    tmp_path: Path, modules: dict[str, str], *, conftest_extra: str = ""
) -> subprocess.CompletedProcess[str]:
    (tmp_path / "conftest.py").write_text(
        "from luxar.conftest import (\n"
        "    _guard_subnormal_arithmetic,\n"
        "    pytest_make_collect_report,\n"
        "    pytest_sessionstart,\n"
        ")\n" + conftest_extra
    )
    for name, body in modules.items():
        (tmp_path / name).write_text(body)
    env = os.environ.copy()
    env.pop("PYTEST_ADDOPTS", None)
    return subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--disable-warnings", *modules],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


def test_ftz_guard_accepts_clean_module(tmp_path: Path) -> None:
    result = _run_guarded_modules(
        tmp_path, {"test_probe.py": "def test_clean():\n    assert 1 + 1 == 2\n"}
    )
    assert result.returncode == 0, result.stdout + result.stderr


def _require_ftz_toggle() -> None:
    torch = pytest.importorskip("torch")
    try:
        supported = torch.set_flush_denormal(True)
    finally:
        torch.set_flush_denormal(False)
    if not supported:
        pytest.skip("host cannot toggle flush-to-zero")


def test_ftz_guard_names_importing_module(tmp_path: Path) -> None:
    _require_ftz_toggle()
    result = _run_guarded_modules(
        tmp_path,
        {
            "test_a.py": "def test_clean():\n    assert True\n",
            "test_b.py": "import torch\ntorch.set_flush_denormal(True)\n"
            "def test_leak():\n    assert True\n",
            "test_c.py": "assert float.fromhex('0x0.0000000000001p-1022') * 1.0 != 0.0\n"
            "def test_clean():\n    assert True\n",
        },
    )
    assert result.returncode == 2, result.stdout + result.stderr
    assert "FTZ/DAZ enabled while importing test_b.py" in result.stdout
    assert "1 error" in result.stdout
    assert "ERROR collecting test_a.py" not in result.stdout
    assert "ERROR collecting test_c.py" not in result.stdout


def test_ftz_guard_restores_after_runtime_leak(tmp_path: Path) -> None:
    _require_ftz_toggle()
    result = _run_guarded_modules(
        tmp_path,
        {
            "test_a.py": "def test_clean():\n    assert True\n",
            "test_b.py": "import torch\ndef test_leak():\n"
            "    assert torch.set_flush_denormal(True)\n",
            "test_c.py": "def test_clean():\n"
            "    assert float.fromhex('0x0.0000000000001p-1022') * 1.0 != 0.0\n",
        },
    )
    assert result.returncode == 1, result.stdout + result.stderr
    assert "FTZ/DAZ enabled by test_b.py" in result.stdout
    assert "3 passed" in result.stdout
    assert "1 error" in result.stdout
    assert "ERROR test_c.py" not in result.stdout


def test_ftz_guard_reports_initial_state(tmp_path: Path) -> None:
    _require_ftz_toggle()
    result = _run_guarded_modules(
        tmp_path,
        {"test_probe.py": "def test_clean():\n    assert True\n"},
        conftest_extra="import torch\ntorch.set_flush_denormal(True)\n",
    )
    assert result.returncode != 0, result.stdout + result.stderr
    assert "FTZ/DAZ enabled before test session" in result.stdout + result.stderr
