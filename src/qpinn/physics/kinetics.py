"""Кинетика фазовых превращений стали 45.

Диффузионное превращение (перлит/бейнит) — уравнение JMAK с правилом
аддитивности Шейля: доля считается по «эквивалентному времени» при переменной
температуре. Мартенситное превращение — уравнение Koistinen–Marburger.
Температура — в К, время — в с, доли фаз — безразмерные в [0, 1].
Сумма долей аустенит + перлит + мартенсит = 1 по построению.
"""

from __future__ import annotations

import numpy as np

from .config import MaterialProperties, load_material

_R = 8.314  # универсальная газовая постоянная, Дж/(моль·К)


def _default_material() -> MaterialProperties:
    """Материал по умолчанию (сталь 45)."""
    return load_material()


def jmak_rate(T: float, jmak: dict[str, float]) -> float:
    """Константа скорости JMAK k(T) = k0·exp(-Q/(R·T)), 1/с. T — в К."""
    return jmak["k0_1_s"] * np.exp(-jmak["Q_J_mol"] / (_R * T))


def diffusional_fraction(
    times: np.ndarray,
    temperatures: np.ndarray,
    material: MaterialProperties | None = None,
) -> np.ndarray:
    """Доля диффузионного превращения (JMAK + аддитивность Шейля).

    Параметры:
        times — массив времён, с;
        temperatures — массив температур той же длины, К;
        material — свойства материала (по умолчанию сталь 45).
    Возвращает массив долей в [0, 1], монотонно не убывающий по времени.
    """
    mat = material or _default_material()
    jmak = mat.jmak
    n = jmak["n"]
    times = np.asarray(times, dtype=float)
    temperatures = np.asarray(temperatures, dtype=float)
    f = np.zeros_like(times)
    f_prev = 0.0
    t_eq = 0.0
    for i in range(1, times.size):
        dt = times[i] - times[i - 1]
        k = jmak_rate(temperatures[i], jmak)
        if f_prev <= 0.0:
            t_eq = 0.0
        else:
            t_eq = (-np.log(1.0 - f_prev) / k) ** (1.0 / n)
        t_eq += dt
        f_new = 1.0 - np.exp(-k * t_eq**n)
        f[i] = min(max(f_new, 0.0), 1.0)
        f_prev = f[i]
    return f


def martensite_fraction(
    T: float | np.ndarray, material: MaterialProperties | None = None
) -> float | np.ndarray:
    """Доля мартенсита (Koistinen–Marburger): f = 1 − exp(−b·(Ms − T)), T < Ms.

    При T ≥ Ms превращение не идёт (f = 0). Температура T — в К, результат в [0, 1].
    """
    mat = material or _default_material()
    dT = np.clip(mat.ms - np.asarray(T, dtype=float), 0.0, None)
    return np.clip(1.0 - np.exp(-mat.b_km * dT), 0.0, 1.0)


def phase_fractions(
    times: np.ndarray,
    temperatures: np.ndarray,
    material: MaterialProperties | None = None,
) -> dict[str, np.ndarray]:
    """Фазовые доли при охлаждении; сумма всех долей равна 1.

    Перлит — диффузионное превращение (JMAK+Шейль); мартенсит образуется из
    остаточного аустенита (1 − f_перлит) по Koistinen–Marburger; аустенит —
    остаток. Возвращает словарь массивов: austenite, pearlite, martensite.
    """
    mat = material or _default_material()
    f_pearlite = diffusional_fraction(times, temperatures, mat)
    f_martensite_raw = np.asarray(martensite_fraction(temperatures, mat), dtype=float)
    f_martensite = f_martensite_raw * (1.0 - f_pearlite)
    f_austenite = 1.0 - f_pearlite - f_martensite
    return {
        "austenite": f_austenite,
        "pearlite": f_pearlite,
        "martensite": f_martensite,
    }
