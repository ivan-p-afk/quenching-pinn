"""Smoke-тест окружения: версия Python и импорт базовых зависимостей."""

from __future__ import annotations

import sys

import numpy
import scipy
import skfem  # noqa: F401  (проверка импорта МКЭ-ядра)
import torch


def test_python_version() -> None:
    """Проект рассчитан на Python 3.12."""
    assert sys.version_info[:2] == (3, 12), (
        f"Ожидался Python 3.12, получен {sys.version.split()[0]}"
    )


def test_core_imports() -> None:
    """Основные научные библиотеки установлены и импортируются."""
    assert numpy.__version__
    assert scipy.__version__
    assert torch.__version__
    assert skfem  # модуль scikit-fem импортирован


def test_torch_cpu() -> None:
    """torch работает в CPU-режиме (CUDA недоступна)."""
    assert not torch.cuda.is_available(), "Ожидался CPU-режим torch"
