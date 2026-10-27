"""CUSUM (SPC): двусторонняя кумулятивная сумма на стандартизованных остатках.

z(t) = (x(t) − mu(t)) / sigma(t);  C⁺ = max(0, C⁺ + z − k);  C⁻ = max(0, C⁻ − z − k).
Стандартные параметры: k = 0.5σ, h = 4σ. Тревога при C⁺ > h или C⁻ > h.
Ловит малые устойчивые сдвиги быстрее карты Шухарта.
"""

from __future__ import annotations

import numpy as np


def run(x: np.ndarray, mu, sigma, k: float = 0.5, h: float = 4.0, eps: float = 1e-9) -> dict:
    """Двусторонний CUSUM. Возвращает C⁺/C⁻, флаги тревог, индекс первой тревоги."""
    x = np.asarray(x, dtype=float)
    mu = np.asarray(mu, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    z = (x - mu) / (sigma + eps)
    cp = np.zeros_like(z)
    cn = np.zeros_like(z)
    for i in range(z.size):
        cp_prev = cp[i - 1] if i else 0.0
        cn_prev = cn[i - 1] if i else 0.0
        cp[i] = max(0.0, cp_prev + z[i] - k)
        cn[i] = max(0.0, cn_prev - z[i] - k)
    alarm = (cp > h) | (cn > h)
    first = int(np.argmax(alarm)) if alarm.any() else -1
    return {"cp": cp, "cn": cn, "alarm": alarm, "first_alarm": first}
