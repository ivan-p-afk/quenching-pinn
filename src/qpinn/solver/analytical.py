"""Аналитическое решение остывания бесконечного цилиндра (ряд Бесселя).

1D радиальная задача: ∂T/∂t = α(∂²T/∂r² + (1/r)∂T/∂r), T(r,0)=T0,
λ ∂T/∂r|_{r=R} = −h(T−T_bath). Решение — ряд по J0(β_n r/R), β_n из
β·J1(β) = Bi·J0(β), Bi = hR/λ. Постоянные свойства. Валидация FEM-решателя.
Температура — в К, координаты — в м.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.special import j0, j1


def _bessel_roots(bi: float, n_terms: int) -> np.ndarray:
    """Положительные корни β·J1(β) = Bi·J0(β) (первые n_terms)."""
    f = lambda b: b * j1(b) - bi * j0(b)
    roots: list[float] = []
    b = 1e-3
    step = 1e-2
    b_max = 10.0 + np.pi * (n_terms + 2)
    while b < b_max and len(roots) < n_terms:
        b_next = b + step
        if f(b) * f(b_next) < 0.0:
            root = brentq(f, b, b_next)
            if root > 1e-6:
                roots.append(root)
        b = b_next
    return np.asarray(roots, dtype=float)


def cylinder_1d_analytic(
    r,
    t: float,
    R: float,
    T0: float,
    T_bath: float,
    h: float,
    k: float,
    rho: float,
    cp: float,
    n_terms: int = 40,
) -> np.ndarray:
    """T(r, t) для бесконечного цилиндра радиуса R с ГУ Ньютона (постоянные свойства).

    r — координата (скаляр/массив), м; t — время, с; k — λ, Вт/(м·К);
    rho — кг/м³; cp — Дж/(кг·К); h — Вт/(м²·К); Bi = hR/λ.
    """
    alpha = k / (rho * cp)
    bi = h * R / k
    betas = _bessel_roots(bi, n_terms)
    r = np.asarray(r, dtype=float)
    amps = 2.0 * j1(betas) / (betas * (j0(betas) ** 2 + j1(betas) ** 2))
    theta = np.zeros_like(r)
    for bn, an in zip(betas, amps):
        theta = theta + an * j0(bn * r / R) * np.exp(-(bn**2) * alpha * t / R**2)
    return T_bath + (T0 - T_bath) * theta
