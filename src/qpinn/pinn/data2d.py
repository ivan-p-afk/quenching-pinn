"""Загрузка FEM-данных для 2D-осесимметричной PINN (r,z,t), зональные сценарии.

Поле — регулярная сетка (r-major: nr × nz узлов) из каталога; строится
интерполятор T(r,z,t) и источник q_фаз(r,z,t). Датчики — из Parquet; зоны
кипения h(z) — из boiling_zones. Единицы: поле °C -> К.
"""

from __future__ import annotations

import numpy as np
from scipy.interpolate import RegularGridInterpolator

from ..physics.boiling_zones import load_boiling_zones
from ..physics.config import load_material
from ..registry.catalog import get_run, load_fields, load_sensors
from .data import sensor_positions


def load_training_data_2d(scenario=None, data_dir=None, run_id=None) -> dict:
    """Подготовить 2D-данные обучения из прогона (зональный сценарий)."""
    if run_id is None:
        if scenario is None:
            raise ValueError("нужен scenario или run_id")
        run_id = f"{scenario}_run00"
    rec = get_run(run_id, data_dir)
    if rec is None:
        raise FileNotFoundError(f"нет прогона {run_id} (сгенерируйте: generate_data.py)")
    if not bool(rec.get("zonal", False)):
        raise ValueError(f"{run_id} не зональный: 2D нужна только при h(z); для равномерных используйте 1D")

    g = load_fields(run_id, data_dir)
    nodes = np.asarray(g["nodes"][:], dtype=float)
    t_grid = np.asarray(g["time"][:], dtype=float)
    T_C = np.asarray(g["T"][:], dtype=float)
    pear = np.asarray(g["pearlite"][:], dtype=float)
    mart = np.asarray(g["martensite"][:], dtype=float)
    r_all, z_all = nodes[0], nodes[1]
    r_grid = np.unique(np.round(r_all, 7))
    z_grid = np.unique(np.round(z_all, 7))
    nr, nz = r_grid.size, z_grid.size
    if T_C.shape[1] != nr * nz:
        raise ValueError("поле не на регулярной r-major сетке (nr×nz)")
    T_3d = T_C.reshape(-1, nr, nz) + 273.15  # К
    p_3d = pear.reshape(-1, nr, nz)
    m_3d = mart.reshape(-1, nr, nz)
    mat = load_material()
    dp = np.gradient(p_3d, t_grid, axis=0)
    dm = np.gradient(m_3d, t_grid, axis=0)
    q_3d = mat.density * (mat.latent_pearlite * dp + mat.latent_martensite * dm)

    T_interp = RegularGridInterpolator((t_grid, r_grid, z_grid), T_3d, bounds_error=False, fill_value=None)
    q_interp = RegularGridInterpolator((t_grid, r_grid, z_grid), q_3d, bounds_error=False, fill_value=0.0)

    sens = load_sensors(run_id, data_dir)
    stime = np.asarray(sens["time_s"].values, dtype=float)
    value_cols = [c for c in sens.columns if c != "time_s"]
    sensor_T = np.vstack([np.asarray(sens[c].values, dtype=float) for c in value_cols]) + 273.15
    pos = sensor_positions(rec["scenario"])

    return {
        "run_id": run_id,
        "scenario": rec["scenario"],
        "R": float(r_grid.max()),
        "L": float(z_grid.max()),
        "t_end": float(t_grid.max()),
        "T0": float(rec["T0_C"]) + 273.15,
        "bath": float(rec["bath_C"]) + 273.15,
        "material": mat,
        "T_interp": T_interp,
        "q_interp": q_interp,
        "sensor_r": np.array([p[0] for p in pos], dtype=float),
        "sensor_z": np.array([p[1] for p in pos], dtype=float),
        "sensor_time": stime,
        "sensor_T": sensor_T,
        "zones": load_boiling_zones(),
        "r_grid": r_grid,
        "z_grid": z_grid,
        "t_grid": t_grid,
    }
