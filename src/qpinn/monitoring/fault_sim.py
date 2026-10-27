"""Сценарии отказов датчиков (накладываются на сигнал/данные прогона).

Все функции принимают чистый сигнал x (в °C), время t (с) и момент начала отказа t0.
Используются в scripts/fault_experiments.py и ноутбуке 07.
"""

from __future__ import annotations

import numpy as np


def stuck(x, t, t0: float):
    """Залипший датчик: значение «застывает» в момент t0 (дальше — константа)."""
    x = np.asarray(x, dtype=float).copy()
    t = np.asarray(t, dtype=float)
    val = float(np.interp(t0, t, x))
    x[t >= t0] = val
    return x


def drift(x, t, t0: float, rate: float = 0.05):
    """Дрейф: линейный сдвиг rate·(t − t0) при t > t0 (по умолчанию +0.05 °C/с)."""
    x = np.asarray(x, dtype=float).copy()
    t = np.asarray(t, dtype=float)
    return x + rate * np.clip(t - t0, 0.0, None)


def outliers(x, t, t0: float, n: int = 10, mag: float = 40.0, seed: int = 0):
    """Одиночные выбросы ±mag (°C) начиная с t0, всего не более n штук."""
    x = np.asarray(x, dtype=float).copy()
    t = np.asarray(t, dtype=float)
    idx = np.where(t >= t0)[0]
    if idx.size == 0:
        return x
    rng = np.random.default_rng(seed)
    pick = rng.choice(idx, size=min(n, idx.size), replace=False)
    sign = rng.choice([-1.0, 1.0], size=pick.size)
    x[pick] += sign * mag * rng.uniform(0.5, 1.0, size=pick.size)
    return x


def dropout(x, t, t0: float, length: int = 10):
    """Пропадание канала: NaN на участке length отсчётов с t0. Возвращает (x_NaN, gap_mask)."""
    x = np.asarray(x, dtype=float).copy()
    t = np.asarray(t, dtype=float)
    gap = np.zeros(x.shape, dtype=bool)
    idx = np.where(t >= t0)[0][:length]
    x[idx] = np.nan
    gap[idx] = True
    return x, gap


def medium_swap(x_other):
    """Подмена среды: подставить сигнал другого прогона (напр. вода вместо масла)."""
    return np.asarray(x_other, dtype=float).copy()


def model_bias(residual, bias: float = 5.0, t0: float = 0.0, t=None):
    """Деградация модели: к невязке добавляется устойчивое смещение bias (°C) после t0."""
    r = np.asarray(residual, dtype=float).copy()
    if t is None:
        return r + bias
    return r + bias * (np.asarray(t, dtype=float) >= t0)
