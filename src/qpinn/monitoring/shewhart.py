"""Карта Шухарта (SPC): индивидуальные значения (I) + скользящий размах (MR).

Базовые линии — по статистике ``n_runs`` здоровых прогонов: для каждой точки
времени mu(t), sigma(t) (разброс между прогонами = естественная вариативность).
Контрольные пределы I-карты: mu ± k·sigma (k=3 — стандарт).
"""

from __future__ import annotations

import numpy as np


def moving_range(x: np.ndarray) -> np.ndarray:
    """Скользящий размах |x[i] − x[i−1]| (длина N−1)."""
    return np.abs(np.diff(np.asarray(x, dtype=float)))


def baseline_stats(values_by_run: np.ndarray) -> dict:
    """Базовые линии по матрице (n_runs, n_samples): mu(t), sigma(t), MR-статистика."""
    v = np.asarray(values_by_run, dtype=float)
    mu = v.mean(axis=0)
    sigma = v.std(axis=0)
    mr = np.array([float(moving_range(row).mean()) for row in v])
    return {"mu": mu, "sigma": sigma, "mr_bar": float(mr.mean()), "n_runs": int(v.shape[0])}


def limits(mu, sigma, k: float = 3.0) -> tuple[np.ndarray, np.ndarray]:
    """Контрольные пределы I-карты: (LCL, UCL) = mu −/+ k·sigma."""
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    return mu - k * sigma, mu + k * sigma


def run(x: np.ndarray, mu, sigma, k: float = 3.0) -> dict:
    """Провести I-карту: флаги выхода за пределы и индекс первой тревоги (−1 если нет)."""
    x = np.asarray(x, dtype=float)
    lcl, ucl = limits(mu, sigma, k)
    out = (x < lcl) | (x > ucl)
    first = int(np.argmax(out)) if out.any() else -1
    return {"alarm": out, "first_alarm": first, "lcl": lcl, "ucl": ucl}
