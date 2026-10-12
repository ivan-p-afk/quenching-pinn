"""Загрузка FEM-данных для PINN — только через registry/catalog.py.

Извлекает радиальный профиль T(r,t) и фазовый источник q_фаз(r,t) из поля
номинального прогона (run00); датчики — из Parquet. Возвращает интерполяторы
и границы для обучения/оценки.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ..physics.config import load_htc, load_material
from ..registry.catalog import get_run, load_fields, load_sensors


def load_training_data(scenario: str = "oil_20", data_dir=None) -> dict:
    """Подготовить данные обучения из run00 сценария (через каталог)."""
    run_id = f"{scenario}_run00"
    rec = get_run(run_id, data_dir)
    if rec is None:
        raise FileNotFoundError(f"нет прогона {run_id} (сгенерируйте: generate_data.py)")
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
    sensor_T = np.vstack([
        np.asarray(sens["T_center_C"].values, dtype=float),
        np.asarray(sens["T_mid_C"].values, dtype=float),
    ]) + 273.15  # К

    return {
        "run_id": run_id,
        "R": float(r_grid.max()),
        "t_end": float(t_field.max()),
        "T0": float(rec["T0_C"]) + 273.15,
        "bath": float(rec["bath_C"]) + 273.15,
        "material": mat,
        "T_interp": T_interp,
        "q_interp": q_interp,
        "sensor_r": np.array([0.0, 0.004]),
        "sensor_time": stime,
        "sensor_T": sensor_T,
        "htc": load_htc()[rec["medium"]],
        "htc_scale": 1.0,
    }
