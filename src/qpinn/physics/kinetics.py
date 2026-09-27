"""Кинетика фазовых превращений стали 45 (TTT/CCT-модель).

Диффузионное превращение (перлит) описано «C-кривой» TTT с инкубационным
периодом и правилом аддитивности Шейля: превращение стартует, когда
∫dt/τ_s(T) ≥ 1, и развивается по ∫dt/τ_f(T). Быстрое охлаждение (вода) не
успевает набрать инкубацию → остаётся аустенит → мартенсит (Koistinen–Марburger)
ниже Ms. Медленное (масло/воздух) → перлит. Температура — в К, время — в с,
доли фаз — в [0, 1]. Сумма аустенит + перлит + мартенсит = 1.
"""

from __future__ import annotations

import numpy as np

from .config import MaterialProperties, load_material


def _default_material() -> MaterialProperties:
    """Материал по умолчанию (сталь 45)."""
    return load_material()


def _ttt_time(T, t_min: float, T_nose: float, width: float) -> np.ndarray:
    """C-кривая: время τ(T) минимально (=t_min) при T_nose, растёт как exp(((T-T_nose)/width)²)."""
    return t_min * np.exp(((np.asarray(T, dtype=float) - T_nose) / width) ** 2)


def incubation_time(T, material: MaterialProperties | None = None) -> np.ndarray:
    """Время инкубации перлита τ_s(T) (C-кривая), с. Температура T — в К."""
    mat = material or _default_material()
    t = mat.ttt
    return _ttt_time(T, t["tau_s_min"], t["T_nose"], t["width_s"])


def completion_time(T, material: MaterialProperties | None = None) -> np.ndarray:
    """Время завершения перлита τ_f(T) (C-кривая), с. Температура T — в К."""
    mat = material or _default_material()
    t = mat.ttt
    return _ttt_time(T, t["tau_f_min"], t["T_nose"], t["width_f"])


def martensite_fraction(
    T: float | np.ndarray, material: MaterialProperties | None = None
) -> float | np.ndarray:
    """Доля мартенсита (Koistinen–Marburger): f = 1 − exp(−b·(Ms − T)), T < Ms.

    При T ≥ Ms превращение не идёт (f = 0). Температура T — в К, результат в [0, 1].
    """
    mat = material or _default_material()
    dT = np.clip(mat.ms - np.asarray(T, dtype=float), 0.0, None)
    return np.clip(1.0 - np.exp(-mat.b_km * dT), 0.0, 1.0)


def _diffusion_window(T, material: MaterialProperties) -> np.ndarray:
    """Маска диффузионного превращения: Ms < T < Ae1."""
    T = np.asarray(T, dtype=float)
    return (T < material.ttt["Ae1"]) & (T > material.ms)


def phase_state_advance(
    f_pearlite,
    f_martensite,
    incubation,
    T,
    dt: float,
    material: MaterialProperties | None = None,
):
    """Продвинуть локальное состояние фаз на шаг dt при температуре T (К), векторно.

    Параметры: f_pearlite, f_martensite, incubation — скаляры или массивы;
    T — температура, К; dt — шаг, с. Диффузионное (перлит) — TTT-модель с
    инкубацией (Scheil) и завершением; мартенсит — Koistinen–Marburger от
    остаточного аустенита. Доли монотонно не убывают.
    Возвращает (f_перлит, f_мартенсит, incubation).
    """
    mat = material or _default_material()
    n = mat.ttt["n"]
    T = np.asarray(T, dtype=float)
    f_p = np.asarray(f_pearlite, dtype=float)
    f_m = np.asarray(f_martensite, dtype=float)
    S = np.asarray(incubation, dtype=float)
    win = _diffusion_window(T, mat)
    tau_s = incubation_time(T, mat)
    tau_f = completion_time(T, mat)
    S_new = S + np.where(win, dt / tau_s, 0.0)
    active = win & (S_new >= 1.0)
    p_prev = np.where(f_p > 0.0, (-np.log(np.clip(1.0 - f_p, 1e-12, 1.0))) ** (1.0 / n), 0.0)
    p_new = p_prev + np.where(active, dt / tau_f, 0.0)
    f_p_new = np.clip(1.0 - np.exp(-p_new**n), 0.0, 1.0)
    f_p_new = np.maximum(f_p_new, f_p)
    f_m_total = martensite_fraction(T, mat)
    f_m_new = np.maximum(f_m, f_m_total * (1.0 - f_p_new))
    f_m_new = np.minimum(f_m_new, 1.0 - f_p_new)
    if np.ndim(f_p_new) == 0:
        return float(f_p_new), float(f_m_new), float(S_new)
    return f_p_new, f_m_new, S_new


def diffusional_fraction(
    times: np.ndarray, temperatures: np.ndarray, material: MaterialProperties | None = None
) -> np.ndarray:
    """Доля перлита вдоль истории T(t) — TTT-модель с инкубацией и аддитивностью.

    Возвращает массив долей в [0, 1], монотонно не убывающий по времени.
    """
    mat = material or _default_material()
    times = np.asarray(times, dtype=float)
    temperatures = np.asarray(temperatures, dtype=float)
    f = np.zeros_like(times)
    f_p = 0.0
    S = 0.0
    for i in range(1, times.size):
        f_p, _f_m, S = phase_state_advance(f_p, 0.0, S, temperatures[i], times[i] - times[i - 1], mat)
        f[i] = f_p
    return f


def phase_fractions(
    times: np.ndarray, temperatures: np.ndarray, material: MaterialProperties | None = None
) -> dict[str, np.ndarray]:
    """Фазовые доли вдоль истории; сумма равна 1 (austenite, pearlite, martensite)."""
    mat = material or _default_material()
    times = np.asarray(times, dtype=float)
    temperatures = np.asarray(temperatures, dtype=float)
    fp = np.zeros_like(times)
    fm = np.zeros_like(times)
    f_p = 0.0
    f_m = 0.0
    S = 0.0
    for i in range(1, times.size):
        f_p, f_m, S = phase_state_advance(f_p, f_m, S, temperatures[i], times[i] - times[i - 1], mat)
        fp[i] = f_p
        fm[i] = f_m
    return {"austenite": 1.0 - fp - fm, "pearlite": fp, "martensite": fm}
