"""Имитатор АСУТП: шум, пропуски (≤2 подряд), редкие выбросы, интерполяция, метки.

Моделирует «измеренные» датчики на основе чистых: добавляет шум σ, редкие
выбросы, пропуски (не более 2 подряд), затем линейно интерполирует пропуски.
Метки времени — регулярная сетка (синхронизация). Температура — в °C.
"""

from __future__ import annotations

import numpy as np

from ..contracts.checks import check_sensor_signal


def simulate_acquisition(
    times: np.ndarray,
    values: np.ndarray,
    sigma_C: float,
    seed: int,
    gap_prob: float = 0.02,
    outlier_prob: float = 0.004,
) -> tuple[np.ndarray, np.ndarray]:
    """Смоделировать «измеренные» датчики.

    times — (T,) времена, с; values — (n_sensors, T) чистые значения, °C;
    sigma_C — СКО шума, °C; seed — детерминированный seed.
    Возвращает (measured (n_sensors, T), gap_mask (n_sensors, T)).
    """
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    n_sensors, n = values.shape
    measured = values + rng.normal(0.0, sigma_C, size=values.shape)
    # редкие выбросы
    for k in range(n_sensors):
        mask = rng.random(n) < outlier_prob
        n_out = int(mask.sum())
        if n_out:
            sign = rng.choice([-1.0, 1.0], size=n_out)
            measured[k, mask] += sign * rng.uniform(20.0, 60.0, size=n_out)
    # пропуски (не более 2 подряд)
    gap_mask = np.zeros((n_sensors, n), dtype=bool)
    for k in range(n_sensors):
        i = 1
        while i < n - 2:
            if rng.random() < gap_prob:
                run_len = int(rng.integers(1, 3))  # 1 или 2
                gap_mask[k, i:i + run_len] = True
                i += run_len + int(rng.integers(1, 6))
            else:
                i += 1
    measured[gap_mask] = np.nan
    # линейная интерполяция пропусков
    for k in range(n_sensors):
        col = measured[k]
        nan = np.isnan(col)
        if nan.any() and (~nan).any():
            col[nan] = np.interp(times[nan], times[~nan], col[~nan])
    check_sensor_signal(times, measured, gap_mask, values, sigma_C)
    return measured, gap_mask
