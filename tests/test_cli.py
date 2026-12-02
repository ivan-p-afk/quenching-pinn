"""Smoke-тесты CLI: --help для скриптов и модуля qpinn.registry."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

_SCRIPTS = [
    "scripts/generate_data.py",
    "scripts/train_all.py",
    "scripts/train_2d.py",
    "scripts/train_inverse.py",
    "scripts/fault_experiments.py",
    "scripts/analytics.py",
]


def _run(*args: str) -> subprocess.CompletedProcess:
    """Запустить подпроцесс из корня проекта с src в PYTHONPATH."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + os.pathsep + env.get("PYTHONPATH", "")
    env["PYTHONIOENCODING"] = "utf-8"
    return subprocess.run(
        [sys.executable, *args], cwd=str(ROOT), capture_output=True,
        encoding="utf-8", errors="replace", env=env, timeout=180,
    )


@pytest.mark.parametrize("script", _SCRIPTS)
def test_script_help(script: str) -> None:
    """Скрипт с CLI отвечает на --help кодом 0 и печатает usage."""
    res = _run(script, "--help")
    assert res.returncode == 0, res.stderr
    assert "usage" in res.stdout.lower()


def test_registry_module_help() -> None:
    """python -m qpinn.registry list --help отвечает кодом 0."""
    res = _run("-m", "qpinn.registry", "list", "--help")
    assert res.returncode == 0, res.stderr
    assert "usage" in res.stdout.lower()
