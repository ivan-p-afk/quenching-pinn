"""Загрузка FEM-данных для PINN — только через registry/catalog.py.

Для 1D-радиальной задачи (равномерные сценарии, adiabatic_ends=True -> T=T(r,t))
извлекает радиальный профиль T(r,t) и фазовый источник q_фаз(r,t) из поля run00,
датчики — из Parquet. Зональные сценарии (T=T(r,z,t), h(z)) требуют 2D (M5) и для
``dim=1`` дают явную ошибку. Единицы: температуры полей — °C в данных -> К на выходе.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ..physics.config import load_htc, load_material, load_scenarios
from ..registry.catalog import get_run, load_fields, load_sensors


def sensor_positions(scenario: str) -> list[tuple[float, float]]:
    """Позиции датчиков (r_m, z_m) из configs/scenarios.yaml (порядок колонок Parquet)."""
    for sc in load_scenarios():
        if sc.name == scenario and sc.sensors:
            return [(s.r_m, s.z_m) for s in sc.sensors]
    return [(0.0, 0.05), (0.004, 0.05)]


def load_training_data(scenario: str | None = None, data_dir=None, dim: int = 1,
                       run_id: str | None = None) -> dict:
    """Подготовить данные обучения из прогона (через каталог).

    ``dim=1`` — 1D-радиальная постановка (только равномерные сценарии);
    ``dim=2`` — 2D-осесимметричная (r,z,t) — пока не реализована (M5).
    ``run_id`` — конкретный прогон (напр. ``oil_20_run03``); по умолчанию
    ``f"{scenario}_run00"``.
    """
    if dim != 1:
        raise NotImplementedError(
            f"dim={dim} (2D осесимметричная r,z,t) ещё не реализована — это шаг M5; "
            "для равномерных сценариев используйте dim=1"
        )
    if run_id is None:
        if scenario is None:
            raise ValueError("нужен scenario или run_id")
        run_id = f"{scenario}_run00"
    rec = get_run(run_id, data_dir)
    if rec is None:
        raise FileNotFoundError(f"нет прогона {run_id} (сгенерируйте: generate_data.py)")
    scenario = rec["scenario"]
    if bool(rec.get("zonal", False)):
        raise ValueError(
            f"сценарий {scenario} зональный: T зависит от z (h(z) из boiling_zones), "
            "1D-радиальная модель неприменима — нужна 2D-постановка (dim=2, M5)"
        )
    g = load_fields(run_id, data_dir)
    nodes = np.asarray(g["nodes"][:], dtype=float)
    t_field = np.asarray(g["time"][:], dtype=float)
    T_C = np.asarray(g["T"][:], dtype=float)
    pear = np.asarray(g["pearlite"][:], dtype=float)
    mart = np.asarray(g["martensite"][:], dtype=float)
    r_all = nodes[0]
    r_key = np.round(r_all, 7)  # согласованное округление для группировки по r
    r_grid = np.unique(r_key)

    def radial(arr: np.ndarray) -> np.ndarray:
        out = np.zeros((arr.shape[0], r_grid.size))
        for j, rv in enumerate(r_grid):
            out[:, j] = arr[:, r_key == rv].mean(axis=1)
        return out

    T_rad = radial(T_C) + 273.15  # К
    p_rad, m_rad = radial(pear), radial(mart)
    mat = load_material()
    dp = np.gradient(p_rad, t_field, axis=0)
    dm = np.gradient(m_rad, t_field, axis=0)
    q = mat.density * (mat.latent_pearlite * dp + mat.latent_martensite * dm)

    T_interp = RegularGridInterpolator((t_field, r_grid), T_rad, bounds_error=False, fill_value=None)
    q_interp = RegularGridInterpolator((t_field, r_grid), q, bounds_error=False, fill_value=0.0)

    sens = load_sensors(run_id, data_dir)
    stime = np.asarray(sens["time_s"].values, dtype=float)
    value_cols = [c for c in sens.columns if c != "time_s"]
    sensor_T = np.vstack([np.asarray(sens[c].values, dtype=float) for c in value_cols]) + 273.15  # К
    pos = sensor_positions(scenario)
    sensor_r = np.array([p[0] for p in pos], dtype=float)
    sensor_z = np.array([p[1] for p in pos], dtype=float)

    return {
        "run_id": run_id,
        "dim": 1,
        "R": float(r_grid.max()),
        "t_end": float(t_field.max()),
        "T0": float(rec["T0_C"]) + 273.15,
        "bath": float(rec["bath_C"]) + 273.15,
        "material": mat,
        "T_interp": T_interp,
        "q_interp": q_interp,
        "sensor_r": sensor_r,
        "sensor_z": sensor_z,
        "sensor_time": stime,
        "sensor_T": sensor_T,
        "htc": load_htc()[rec["medium"]],
        "htc_scale": 1.0,
    }
