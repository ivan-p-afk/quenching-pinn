"""Тесты физики: свойства, кинетика, HTC, реестр формул."""

from __future__ import annotations

import numpy as np
import pytest

from qpinn.physics import htc, kinetics, properties
from qpinn.physics.config import load_htc, load_material, load_scenarios
from qpinn.registry.formulas import FORMULAS

_T_C = np.linspace(20.0, 1000.0, 60)
_T_K = _T_C + 273.15


def test_conductivity_positive() -> None:
    """λ(T) положительна на всём диапазоне 20–1000 °C."""
    assert np.all(properties.thermal_conductivity(_T_K) > 0.0)


def test_cp_positive() -> None:
    """c_p(T) положительна на всём диапазоне 20–1000 °C."""
    assert np.all(properties.specific_heat_capacity(_T_K) > 0.0)


def test_density_positive() -> None:
    """Плотность стали 45 положительна и равна 7850 кг/м³."""
    assert properties.density() == pytest.approx(7850.0)


def test_conductivity_curie_dip() -> None:
    """λ имеет локальный провал у точки Кюри (~770 °C)."""
    lam = properties.thermal_conductivity
    t_curie = 770.0 + 273.15
    assert lam(t_curie) < lam(500.0 + 273.15)
    assert lam(t_curie) < lam(900.0 + 273.15)


def test_cp_curie_peak() -> None:
    """c_p имеет локальный пик у точки Кюри."""
    cp = properties.specific_heat_capacity
    assert cp(760.0 + 273.15) > cp(400.0 + 273.15)
    assert cp(760.0 + 273.15) > cp(900.0 + 273.15)


def test_jmak_bounds_and_monotone() -> None:
    """Доля диффузионного превращения в [0,1] и монотонно не убывает."""
    mat = load_material()
    t = np.linspace(0.0, 60.0, 300)
    T = np.full_like(t, 650.0 + 273.15)  # изотермическая выдержка
    f = kinetics.diffusional_fraction(t, T, mat)
    assert np.all((f >= 0.0) & (f <= 1.0))
    assert np.all(np.diff(f) >= -1e-12)


def test_martensite_bounds_and_monotone() -> None:
    """Доля мартенсита в [0,1] и не убывает при снижении T ниже Ms."""
    mat = load_material()
    T = np.linspace(400.0 + 273.15, 20.0 + 273.15, 100)  # T убывает
    fm = kinetics.martensite_fraction(T, mat)
    assert np.all((fm >= 0.0) & (fm <= 1.0))
    assert np.all(np.diff(fm) >= -1e-12)


def test_phase_fractions_sum_one() -> None:
    """Сумма фазовых долей равна 1, каждая доля в [0,1]."""
    mat = load_material()
    t = np.linspace(0.0, 40.0, 120)
    T = np.linspace(700.0 + 273.15, 20.0 + 273.15, 120)
    frac = kinetics.phase_fractions(t, T, mat)
    total = frac["austenite"] + frac["pearlite"] + frac["martensite"]
    assert np.allclose(total, 1.0, atol=1e-9)
    for arr in frac.values():
        assert np.all((arr >= -1e-12) & (arr <= 1.0 + 1e-12))


def test_htc_positive_all_media() -> None:
    """HTC положителен для всех сред и перегревов."""
    media = load_htc()
    dT = np.linspace(1.0, 880.0, 800)
    for params in media.values():
        h = htc.heat_transfer_coefficient(dT + 293.15, 293.15, params)
        assert np.all(h > 0.0)


@pytest.mark.parametrize(
    "medium, low, high",
    [
        ("water", 3000.0, 10000.0),
        ("oil_i20", 500.0, 1500.0),
        ("polymer", 1500.0, 3500.0),
    ],
)
def test_htc_peak_ranges(medium: str, low: float, high: float) -> None:
    """Пик HTC попадает в ориентировочный диапазон из ТЗ."""
    params = load_htc()[medium]
    dT = np.linspace(1.0, 880.0, 4000)
    h = htc.heat_transfer_coefficient(dT + 293.15, 293.15, params)
    assert low <= float(np.max(h)) <= high


def test_htc_smooth_stitching() -> None:
    """Сшивка режимов гладкая: производная непрерывна (нет скачков)."""
    params = load_htc()["water"]
    dT = np.linspace(1.0, 880.0, 4000)
    h = htc.heat_transfer_coefficient(dT + 293.15, 293.15, params)
    dh = np.gradient(h, dT)
    assert np.all(np.isfinite(dh))
    jumps = np.abs(np.diff(dh))
    assert jumps.max() < 0.1 * np.abs(dh).max()


def test_scenarios_loaded() -> None:
    """Загружается 11 сценариев; номинальные имеют поля 10 Гц."""
    scenarios = load_scenarios()
    assert len(scenarios) == 11
    nominals = [s for s in scenarios if s.nominal]
    assert nominals
    assert all(s.field_hz == pytest.approx(10.0) for s in nominals)


def test_formulas_registry_complete() -> None:
    """У каждой формулы есть latex-строка и непустой docstring."""
    assert len(FORMULAS) >= 9
    for name, fn in FORMULAS.items():
        assert isinstance(name, str) and name
        assert fn.__doc__ and fn.__doc__.strip()
        assert hasattr(fn, "latex")
        assert isinstance(fn.latex, str) and len(fn.latex) > 5
        assert fn() == fn.latex


def test_ttt_fast_cooling_suppresses_pearlite() -> None:
    """Быстрое охлаждение (вода) не набирает инкубацию -> перлита почти нет."""
    mat = load_material()
    t = np.linspace(0.0, 10.0, 500)  # 10 с, ~88 °C/с
    T = np.linspace(900.0 + 273.15, 20.0 + 273.15, 500)
    f = kinetics.diffusional_fraction(t, T, mat)
    assert f[-1] < 0.1
