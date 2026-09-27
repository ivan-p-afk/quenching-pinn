"""Зоны кипения вдоль образующей прутка.

h зависит от осевой координаты z: вдоль образующей выделены зоны, каждая со
своей кривой кипения (параметрами режимов из physics/htc.py). Внутри зоны
коэффициент теплоотдачи вычисляется по режимам (htc.heat_transfer_coefficient).
Температура — в К, z — в м, h — Вт/(м²·К).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import (
    ConvectionParams,
    FilmParams,
    HTCParams,
    NucleateParams,
    TransitionParams,
    load_yaml,
)
from .htc import heat_transfer_coefficient


@dataclass(frozen=True)
class BoilingZone:
    """Зона кипения: диапазон z [z_min, z_max) и параметры режимов."""

    name: str
    label: str
    z_min: float  # м
    z_max: float  # м
    params: HTCParams


def _params_from_mapping(zone: dict, name: str, label: str) -> HTCParams:
    """Построить HTCParams из словаря зоны YAML."""
    return HTCParams(
        name=name,
        label=label,
        film=FilmParams(h=float(zone["film"]["h"])),
        transition=TransitionParams(
            dT_mid=float(zone["transition"]["dT_mid"]),
            width=float(zone["transition"]["width"]),
        ),
        nucleate=NucleateParams(
            h_peak=float(zone["nucleate"]["h_peak"]),
            dT_peak=float(zone["nucleate"]["dT_peak"]),
            width=float(zone["nucleate"]["width"]),
        ),
        convection=ConvectionParams(
            coef=float(zone["convection"]["coef"]),
            eps=float(zone["convection"]["eps"]),
        ),
        calibratable=True,
    )


def load_boiling_zones(relative_path: str = "configs/boiling_zones.yaml") -> list[BoilingZone]:
    """Загрузить зоны кипения из YAML (z переводится в метры)."""
    raw = load_yaml(relative_path)
    zones: list[BoilingZone] = []
    for z in raw["zones"]:
        name = str(z["name"])
        label = str(z.get("label", name))
        zones.append(
            BoilingZone(
                name=name,
                label=label,
                z_min=float(z["z_min_mm"]) * 1e-3,
                z_max=float(z["z_max_mm"]) * 1e-3,
                params=_params_from_mapping(z, name, label),
            )
        )
    return zones


def zone_for_z(z: float, zones: list[BoilingZone]) -> BoilingZone:
    """Найти зону, содержащую координату z (м)."""
    z = float(z)
    for zn in zones:
        if zn.z_min <= z < zn.z_max:
            return zn
    return zones[-1] if z >= zones[-1].z_max else zones[0]


def htc_by_z(z, T_surface, T_bath, zones: list[BoilingZone]) -> np.ndarray:
    """Коэффициент теплоотдачи h(z, T_пов, T_ванны), Вт/(м²·К).

    z — координата (скаляр или массив любой формы), м; T_surface, T_bath — К.
    Для каждой точки z берётся зона и вычисляется h по режимам кипения.
    """
    z_arr = np.asarray(z, dtype=float)
    shape = z_arr.shape
    zf = z_arr.reshape(-1)
    Ts = np.broadcast_to(np.asarray(T_surface, dtype=float), shape).reshape(-1)
    Tb = np.broadcast_to(np.asarray(T_bath, dtype=float), shape).reshape(-1)
    out = np.empty_like(zf)
    for i, zi in enumerate(zf):
        zn = zone_for_z(zi, zones)
        out[i] = float(heat_transfer_coefficient(Ts[i], Tb[i], zn.params))
    if shape == ():
        return float(out[0])
    return out.reshape(shape)
