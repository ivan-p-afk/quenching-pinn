"""Тесты M7: SPC — карты Шухарта, CUSUM, инъекции отказов.

Свойства карт проверяются на КОНТРОЛИРУЕМЫХ (синтетических) сигналах с известной
sigma: CUSUM ловит малый устойчивый сдвиг, карта Шухарта — одиночный выброс;
ложные тревоги на здоровом N(0,1) ~ 3 sigma. (Реальные невязки PINN ограничены
DOE-разбросом — это документируется в ноутбуке 07 и отчёте.)
"""

from __future__ import annotations

import numpy as np
import pytest

from qpinn.monitoring import cusum, fault_sim, shewhart


def test_shewhart_limits_and_alarm() -> None:
    """Пределы mu±3σ: 2.9σ — нет тревоги, 3.5σ — тревога в этой точке."""
    mu, sig = np.zeros(3), np.ones(3)
    r = shewhart.run(np.array([0.5, -1.0, 2.9]), mu, sig)
    assert not r["alarm"].any()
    r2 = shewhart.run(np.array([0.5, 3.5, -0.2]), mu, sig)
    assert bool(r2["alarm"][1]) and r2["first_alarm"] == 1


def test_cusum_faster_than_shewhart_for_small_shift() -> None:
    """Малый устойчивый сдвиг +1.2σ: Шухарт не ловит, CUSUM ловит (быстрее)."""
    x = np.zeros(120)
    x[60:] = 1.0                               # малый устойчивый сдвиг +1σ (детерминированно)
    mu, sig = np.zeros(120), np.ones(120)
    sh = shewhart.run(x, mu, sig)
    cu = cusum.run(x, mu, sig, k=0.5, h=4.0)
    assert sh["first_alarm"] == -1             # 1σ < 3σ — карта Шухарта молчит
    assert 60 <= cu["first_alarm"] < 120       # CUSUM накапливает и ловит


def test_shewhart_faster_than_cusum_for_outlier() -> None:
    """Одиночный выброс 4σ: Шухарт ловит сразу (в точке), CUSUM — нет."""
    x = np.zeros(200)
    x[150] = 4.0                               # одиночный выброс 4σ (детерминированно)
    mu, sig = np.zeros(200), np.ones(200)
    sh = shewhart.run(x, mu, sig)
    cu = cusum.run(x, mu, sig, k=0.5, h=4.0)
    assert sh["first_alarm"] == 150            # Шухарт — сразу на выбросе
    assert cu["first_alarm"] == -1             # CUSUM: C+=3.5<4 — одиночный не ловит


def test_false_alarms_level_3sigma() -> None:
    """Здоровый N(0,1): доля ложных точек при 3σ ~ 0.27 % (< 1 %)."""
    rng = np.random.default_rng(2)
    R = rng.normal(0.0, 1.0, (20, 300))
    mu, sig = np.zeros(300), np.ones(300)
    alarm_pts = sum(int(shewhart.run(row, mu, sig)["alarm"].sum()) for row in R)
    assert alarm_pts / R.size < 0.01


def test_fault_sim_functions() -> None:
    """Инъекции отказов: залипание, дрейф, выбросы, пропадание."""
    t = np.linspace(0.0, 10.0, 101)
    x = 900.0 - 50.0 * t
    xs = fault_sim.stuck(x, t, 5.0)
    i = int(np.argmax(t >= 5.0))
    assert np.allclose(xs[i:], xs[i])
    xd = fault_sim.drift(x, t, 5.0, rate=1.0)
    assert np.isclose(xd[-1] - x[-1], 5.0, atol=0.2)
    xo = fault_sim.outliers(x, t, 5.0, n=5, mag=40.0)
    assert np.abs(xo - x).max() >= 20.0
    fx, gap = fault_sim.dropout(x, t, 5.0, length=10)
    assert bool(gap.sum() == 10) and bool(np.isnan(fx[gap]).all())
