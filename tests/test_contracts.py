"""Тесты контрактов: каждая проверка ловит нарушение и пропускает валидные данные."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from qpinn.contracts import (
    ContractViolation,
    check_checkpoint,
    check_cooling_rate,
    check_energy_balance,
    check_maximum_principle,
    check_no_long_gaps,
    check_pde_residual,
    check_phase_fractions,
    check_pinn_input,
    check_sensor_mae,
    check_sensor_signal,
    check_storage_budget,
    check_temperature_range,
    check_unique_run_ids,
    invariant,
    postcondition,
    precondition,
)


def _raises(code: str):
    return pytest.raises(ContractViolation, match=code)


# ---------------------------- acquisition (°C) ----------------------------

def test_temperature_range() -> None:
    """T∈[20;1000] °C; вне диапазона и NaN — нарушение."""
    check_temperature_range(np.array([100.0, 500.0, 900.0]))
    with _raises("TEMP_RANGE"):
        check_temperature_range(np.array([100.0, 1500.0]))
    with _raises("TEMP_NAN"):
        check_temperature_range(np.array([100.0, np.nan]))


def test_no_long_gaps() -> None:
    """Пропуски ≤2 подряд; 3 подряд — нарушение."""
    check_no_long_gaps(np.array([[0, 1, 0], [0, 0, 1]], dtype=bool))
    with _raises("GAP_TOO_LONG"):
        check_no_long_gaps(np.array([[0, 1, 1, 1, 0]], dtype=bool))


def test_cooling_rate() -> None:
    """|dT/dt| ≤ порог; постоянные скачки — нарушение."""
    t = np.linspace(0.0, 60.0, 601)
    ref = np.vstack([900.0 - 100.0 * t / np.sqrt(1.0 + (t / 5.0) ** 2)] * 2)
    rng = np.random.default_rng(0)
    valid = ref + rng.normal(0.0, 1.0, ref.shape)
    check_cooling_rate(t, valid, ref, sigma_C=1.0)
    broken = valid.copy()
    broken[:, 1::2] += 300.0
    with _raises("RATE_TOO_HIGH"):
        check_cooling_rate(t, broken, ref, sigma_C=1.0)


def test_sensor_signal_integration() -> None:
    """Комплексная проверка проходит на валидном сигнале."""
    t = np.linspace(0.0, 60.0, 601)
    ref = np.vstack([900.0 - 100.0 * t / np.sqrt(1.0 + (t / 5.0) ** 2)] * 2)
    measured = ref + np.random.default_rng(1).normal(0.0, 1.0, ref.shape)
    gap = np.zeros_like(measured, dtype=bool)
    check_sensor_signal(t, measured, gap, ref, sigma_C=1.0)


# ---------------------------- solver (K) ----------------------------

def test_energy_balance() -> None:
    """Невязка энергобаланса ≤1%."""
    check_energy_balance(99.5, 1000.0, 900.0, tol=0.01)
    with _raises("ENERGY_BALANCE"):
        check_energy_balance(80.0, 1000.0, 900.0, tol=0.01)


def test_maximum_principle() -> None:
    """Принцип максимума (в К)."""
    check_maximum_principle(np.array([300.0, 600.0, 1170.0]), T_min=293.15, T_max=1173.15)
    with _raises("MAX_PRINCIPLE"):
        check_maximum_principle(np.array([300.0, 2000.0]), T_min=293.15, T_max=1173.15)


def test_phase_fractions() -> None:
    """Σf=1 и f∈[0,1]."""
    p = np.array([0.0, 0.0])
    m = np.array([0.96, 0.9])
    check_phase_fractions(p, m, 1.0 - p - m)
    with _raises("PHASE_SUM"):
        check_phase_fractions(np.array([0.5]), np.array([0.5]), np.array([0.5]))
    with _raises("PHASE_RANGE"):
        check_phase_fractions(np.array([1.5]), np.array([0.0]), np.array([0.0]))


# ---------------------------- catalog ----------------------------

def test_unique_run_ids() -> None:
    """Уникальность run_id."""
    check_unique_run_ids(pd.DataFrame({"run_id": ["a", "b"]}))
    with _raises("DUP_RUN_ID"):
        check_unique_run_ids(pd.DataFrame({"run_id": ["a", "a"]}))


def test_storage_budget(tmp_path) -> None:
    """Размер данных ≤ бюджета."""
    (tmp_path / "f.bin").write_bytes(b"x" * 1000)
    check_storage_budget(tmp_path, max_bytes=1_000_000)
    with _raises("STORAGE_BUDGET"):
        check_storage_budget(tmp_path, max_bytes=100)


# ---------------------------- pinn ----------------------------

def test_pinn_checks() -> None:
    """Проверки PINN: вход, чекпоинт, невязка PDE, MAE."""
    check_pinn_input(np.array([0.1, 0.5, 0.9]), 0.0, 1.0)
    with _raises("PINN_INPUT_RANGE"):
        check_pinn_input(np.array([0.1, 1.5]), 0.0, 1.0)
    check_checkpoint({"model": 1, "optimizer": 2})
    with _raises("CKPT_INVALID"):
        check_checkpoint({"model": 1})
    check_pde_residual(1e-4, 1e-3)
    with _raises("PDE_RESIDUAL"):
        check_pde_residual(1e-1, 1e-3)
    check_sensor_mae(0.5, 1.0)
    with _raises("SENSOR_MAE"):
        check_sensor_mae(2.0, 1.0)


# ---------------------------- decorators ----------------------------

def test_decorators() -> None:
    """precondition / postcondition ловят нарушения."""
    def _positive(x):
        if x <= 0:
            raise ContractViolation("POS", "test", "x должен быть > 0")

    @precondition(_positive)
    def f(x):
        return x * 2

    assert f(3) == 6
    with _raises("POS"):
        f(-1)

    def _nonneg_result(res, *a, **k):
        if res < 0:
            raise ContractViolation("NEG", "test", "результат < 0")

    @postcondition(_nonneg_result)
    def g(x):
        return x

    assert g(5) == 5
    with _raises("NEG"):
        g(-2)


def test_invariant() -> None:
    """Инвариант объекта ловится до/после метода."""
    class Box:
        def __init__(self, v):
            self.v = v

        def _check(self):
            if self.v < 0:
                raise ContractViolation("BOX", "test", "v < 0")

        @invariant(lambda self: self._check())
        def set(self, v):
            self.v = v

    b = Box(5)
    b.set(3)
    with _raises("BOX"):
        b.set(-1)
