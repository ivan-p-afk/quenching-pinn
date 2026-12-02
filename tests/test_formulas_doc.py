"""Тест синхронизации docs/physics_formulas.md с реестром формул."""

from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_generator():
    """Загрузить scripts/generate_formulas_doc.py как модуль."""
    path = ROOT / "scripts" / "generate_formulas_doc.py"
    spec = importlib.util.spec_from_file_location("generate_formulas_doc", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_physics_formulas_doc_in_sync() -> None:
    """docs/physics_formulas.md совпадает с выводом scripts/generate_formulas_doc.py."""
    generated = _load_generator().build_markdown()
    actual = (ROOT / "docs" / "physics_formulas.md").read_text(encoding="utf-8")
    assert actual == generated, (
        "docs/physics_formulas.md устарел — запустите scripts/generate_formulas_doc.py"
    )
