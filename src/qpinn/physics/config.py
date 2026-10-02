"""Конфигурация физики: dataclasses и загрузка YAML-файлов.

Температуры в YAML задаются в градусах Цельсия (°C) как справочные данные,
а внутри расчёта используются в кельвинах (К). Перевод °C→К выполняется здесь,
при загрузке, поэтому во всех физических функциях температура — в К.
Пути к конфигам — относительные, от корня проекта (pathlib).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import yaml

_T0_K = 273.15


def project_root() -> Path:
    """Вернуть корень проекта (папка с configs/, src/, scripts/)."""
    # src/qpinn/physics/config.py -> parents[3] == корень проекта
    return Path(__file__).resolve().parents[3]


def load_yaml(relative_path: str) -> dict[str, Any]:
    """Прочитать YAML-файл относительно корня проекта."""
    path = project_root() / relative_path
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def celsius_to_kelvin(t_c: float | np.ndarray) -> float | np.ndarray:
    """Перевести температуру из °C в К (скаляр или массив)."""
    arr = np.asarray(t_c, dtype=float) + _T0_K
    return float(arr) if arr.ndim == 0 else arr


def kelvin_to_celsius(t_k: float | np.ndarray) -> float | np.ndarray:
    """Перевести температуру из К в °C (скаляр или массив)."""
    arr = np.asarray(t_k, dtype=float) - _T0_K
    return float(arr) if arr.ndim == 0 else arr


@dataclass(frozen=True)
class Curve:
    """Кусочно-линейная зависимость y(x) по опорным точкам (x — возрастает)."""

    x: np.ndarray
    y: np.ndarray

    def __call__(self, x_new) -> Any:
        """Интерполировать значения в точках ``x_new``."""
        return np.interp(x_new, self.x, self.y)


@dataclass(frozen=True)
class MaterialProperties:
    """Свойства и кинетика материала (сталь 45). Температуры — в К."""

    grade: str
    density: float
    lambda_curve: Curve
    cp_curve: Curve
    ms: float
    b_km: float
    latent_pearlite: float
    latent_martensite: float
    ttt: dict[str, float]


@dataclass(frozen=True)
class FilmParams:
    """Плёночный режим: плато коэффициента теплоотдачи, Вт/(м²·К)."""

    h: float


@dataclass(frozen=True)
class TransitionParams:
    """Переходный режим: центр dT_mid и ширина width сигмоида, К."""

    dT_mid: float
    width: float


@dataclass(frozen=True)
class NucleateParams:
    """Пузырьковый режим: пик h_peak при dT_peak, ширина width, К."""

    h_peak: float
    dT_peak: float
    width: float


@dataclass(frozen=True)
class ConvectionParams:
    """Конвективный режим: h = coef·ΔT^0.25, регуляризация eps, К."""

    coef: float
    eps: float


@dataclass(frozen=True)
class HTCParams:
    """Параметры кривой теплоотдачи для одной охлаждающей среды."""

    name: str
    label: str
    film: FilmParams
    transition: TransitionParams
    nucleate: NucleateParams
    convection: ConvectionParams
    calibratable: bool = True


@dataclass(frozen=True)
class Sensor:
    """Датчик температуры: координаты (r, z) в метрах."""

    name: str
    r_m: float
    z_m: float


@dataclass(frozen=True)
class Scenario:
    """Сценарий охлаждения прутка. Температуры T0/bath — в К."""

    name: str
    grade: str
    diameter_m: float
    length_m: float
    T0: float
    medium: str
    bath: float
    sensors: tuple[Sensor, ...] = field(default_factory=tuple)
    sensor_hz: float = 10.0
    field_hz: float = 1.0
    nominal: bool = False
    zonal: bool = False


def load_material(relative_path: str = "configs/steel45.yaml") -> MaterialProperties:
    """Загрузить свойства материала из YAML (температуры переводятся в К)."""
    raw = load_yaml(relative_path)
    lam = raw["thermal_conductivity"]
    cp = raw["specific_heat"]
    kin = raw["kinetics"]
    return MaterialProperties(
        grade=str(raw["grade"]),
        density=float(raw["density_kg_m3"]),
        lambda_curve=Curve(
            celsius_to_kelvin(np.asarray(lam["temperatures_C"], dtype=float)),
            np.asarray(lam["values_W_mK"], dtype=float),
        ),
        cp_curve=Curve(
            celsius_to_kelvin(np.asarray(cp["temperatures_C"], dtype=float)),
            np.asarray(cp["values_J_kgK"], dtype=float),
        ),
        ms=celsius_to_kelvin(kin["Ms_C"]),
        b_km=float(kin["b_KM_per_K"]),
        latent_pearlite=float(kin["latent_pearlite_J_kg"]),
        latent_martensite=float(kin["latent_martensite_J_kg"]),
        ttt={
            "Ae1": celsius_to_kelvin(kin["ttt"]["Ae1_C"]),
            "T_nose": celsius_to_kelvin(kin["ttt"]["T_nose_C"]),
            "tau_s_min": float(kin["ttt"]["tau_s_min_s"]),
            "tau_f_min": float(kin["ttt"]["tau_f_min_s"]),
            "width_s": float(kin["ttt"]["width_s_K"]),
            "width_f": float(kin["ttt"]["width_f_K"]),
            "n": float(kin["ttt"]["n"]),
        },
    )


def load_htc(relative_path: str = "configs/htc.yaml") -> dict[str, HTCParams]:
    """Загрузить параметры HTC по средам из YAML."""
    raw = load_yaml(relative_path)
    result: dict[str, HTCParams] = {}
    for name, m in raw["media"].items():
        result[name] = HTCParams(
            name=name,
            label=str(m["label"]),
            film=FilmParams(h=float(m["film"]["h"])),
            transition=TransitionParams(
                dT_mid=float(m["transition"]["dT_mid"]),
                width=float(m["transition"]["width"]),
            ),
            nucleate=NucleateParams(
                h_peak=float(m["nucleate"]["h_peak"]),
                dT_peak=float(m["nucleate"]["dT_peak"]),
                width=float(m["nucleate"]["width"]),
            ),
            convection=ConvectionParams(
                coef=float(m["convection"]["coef"]),
                eps=float(m["convection"]["eps"]),
            ),
            calibratable=bool(m.get("calibratable", True)),
        )
    return result


def load_scenarios(relative_path: str = "configs/scenarios.yaml") -> list[Scenario]:
    """Загрузить список сценариев из YAML (температуры переводятся в К)."""
    raw = load_yaml(relative_path)
    d = raw["defaults"]
    sensors = tuple(
        Sensor(str(s["name"]), float(s["r_m"]), float(s["z_m"])) for s in d["sensors"]
    )
    result: list[Scenario] = []
    for sc in raw["scenarios"]:
        result.append(
            Scenario(
                name=str(sc["name"]),
                grade=str(d["grade"]),
                diameter_m=float(d["diameter_m"]),
                length_m=float(d["length_m"]),
                T0=celsius_to_kelvin(d["T0_C"]),
                medium=str(sc.get("medium", "zonal")),
                bath=celsius_to_kelvin(sc["bath_C"]),
                sensors=sensors,
                sensor_hz=float(d.get("sensor_hz", 10.0)),
                field_hz=float(sc.get("field_hz", d.get("field_hz", 1.0))),
                nominal=bool(sc.get("nominal", False)),
                zonal=bool(sc.get("zonal", False)),
            )
        )
    return result
