"""Кривые теплоотдачи (HTC) по режимам кипения.

Коэффициент теплоотдачи h(ΔT) строится как сумма гладкого «фона» (переход
конвекция ↔ плёночное кипение через сигмоид) и гауссова пика пузырькового
кипения. Все компоненты бесконечно дифференцируемы, поэтому сшивка режимов
гладкая — без разрывов производной.

Режимы:
- конвективный: h = coef·ΔT^0.25 (гладко регуляризован у нуля, eps);
- переходный: сигмоидальный переход от конвекции к плёночному плато;
- плёночный: плато h_film при больших перегревах;
- пузырьковый: гауссов пик h_peak c центром dT_peak.

Температура — в К; перегрев ΔT = T_поверхности − T_ванны — в К;
коэффициент теплоотдачи — Вт/(м²·К).
"""

from __future__ import annotations

import numpy as np

from .config import HTCParams


def _sigmoid(x: np.ndarray) -> np.ndarray:
    """Логистическая функция 1/(1+exp(−x))."""
    return 1.0 / (1.0 + np.exp(-x))


def regime_film(dT: np.ndarray, params: HTCParams) -> np.ndarray:
    """Плёночный режим: плато h_film, Вт/(м²·К) (большие перегревы)."""
    return np.full_like(np.asarray(dT, dtype=float), params.film.h)


def regime_convection(dT: np.ndarray, params: HTCParams) -> np.ndarray:
    """Конвективный режим: h = coef·ΔT^0.25, гладко регуляризован (eps) у нуля."""
    x = np.asarray(dT, dtype=float)
    eps = params.convection.eps
    smooth_dT = np.sqrt(x**2 + eps**2)
    return params.convection.coef * smooth_dT**0.25


def regime_nucleate(dT: np.ndarray, params: HTCParams) -> np.ndarray:
    """Пузырьковый режим: гауссов пик h_peak с центром dT_peak и шириной width."""
    n = params.nucleate
    x = np.asarray(dT, dtype=float)
    return n.h_peak * np.exp(-(((x - n.dT_peak) / n.width) ** 2))


def _baseline(dT: np.ndarray, params: HTCParams) -> np.ndarray:
    """Плавный фон: переход конвекция→плёночное кипение (сигмоид по переходу)."""
    h_conv = regime_convection(dT, params)
    h_film = regime_film(dT, params)
    t = params.transition
    w = _sigmoid((np.asarray(dT, dtype=float) - t.dT_mid) / t.width)
    return h_conv + (h_film - h_conv) * w


def heat_transfer_coefficient(
    T_surface: float | np.ndarray,
    T_bath: float | np.ndarray,
    params: HTCParams,
) -> np.ndarray:
    """Коэффициент теплоотдачи h(T_поверхности, T_ванны), Вт/(м²·К).

    ΔT = T_surface − T_bath (перегрев, К). Возвращает h = фон(ΔT) + пик(ΔT).
    Функция гладкая по ΔT > 0 (режимы сшиты без разрывов производной).
    """
    dT = np.asarray(T_surface, dtype=float) - np.asarray(T_bath, dtype=float)
    dT = np.maximum(dT, 0.0)
    return _baseline(dT, params) + regime_nucleate(dT, params)
