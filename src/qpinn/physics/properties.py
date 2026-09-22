"""Теплофизические свойства стали 45: λ(T), c_p(T), ρ.

Зависимости λ(T) и c_p(T) — кусочно-линейные аппроксимации справочных данных
(сталь 45) по таблицам из configs/steel45.yaml. Температура задаётся в К.

Источники (справочные данные по стали 45):
- Чиркин В.С. «Теплофизические свойства материалов ядерной техники» — таблицы
  λ(T), c_p(T) для углеродистых конструкционных сталей.
- «Марочник сталей и сплавов» (под ред. А.С. Зубченко) — теплофизические
  свойства стали 45; положение точки Кюри ~770 °C.
Значения — приближённые модельные фиты, уточняются при калибровке.
"""

from __future__ import annotations

import numpy as np

from .config import MaterialProperties, load_material

_DEFAULT: MaterialProperties | None = None


def _default_material() -> MaterialProperties:
    """Материал по умолчанию (ленивая загрузка стали 45)."""
    global _DEFAULT
    if _DEFAULT is None:
        _DEFAULT = load_material()
    return _DEFAULT


def thermal_conductivity(
    T: float | np.ndarray, material: MaterialProperties | None = None
) -> float | np.ndarray:
    """Коэффициент теплопроводности λ(T), Вт/(м·К). Температура T — в К."""
    mat = material or _default_material()
    return mat.lambda_curve(T)


def specific_heat_capacity(
    T: float | np.ndarray, material: MaterialProperties | None = None
) -> float | np.ndarray:
    """Удельная теплоёмкость c_p(T), Дж/(кг·К). Температура T — в К."""
    mat = material or _default_material()
    return mat.cp_curve(T)


def density(material: MaterialProperties | None = None) -> float:
    """Плотность ρ, кг/м³ (для стали 45 — постоянная, 7850)."""
    mat = material or _default_material()
    return mat.density


def thermal_diffusivity(
    T: float | np.ndarray, material: MaterialProperties | None = None
) -> float | np.ndarray:
    """Температуропроводность a = λ/(ρ·c_p), м²/с. Температура T — в К."""
    mat = material or _default_material()
    return mat.lambda_curve(T) / (mat.density * mat.cp_curve(T))
