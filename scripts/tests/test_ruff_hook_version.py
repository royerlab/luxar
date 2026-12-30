"""Keep the Ruff commit hook aligned with the development environment."""

from __future__ import annotations

import tomllib
from pathlib import Path

import yaml

REPO = Path(__file__).parents[2]


def test_ruff_hook_matches_dev_pin() -> None:
    pyproject = tomllib.loads((REPO / "pyproject.toml").read_text())
    ruff_pins = [
        dependency.removeprefix("ruff==")
        for dependency in pyproject["project"]["optional-dependencies"]["dev"]
        if dependency.startswith("ruff==")
    ]
    assert len(ruff_pins) == 1, "Expected one exact Ruff pin in the dev extra"

    hooks = yaml.safe_load((REPO / ".pre-commit-config.yaml").read_text())
    ruff_revs = [
        repo["rev"]
        for repo in hooks["repos"]
        if repo["repo"] == "https://github.com/astral-sh/ruff-pre-commit"
    ]
    assert ruff_revs == [f"v{ruff_pins[0]}"], (
        "ruff-pre-commit rev must match the Ruff pin in pyproject.toml"
    )
