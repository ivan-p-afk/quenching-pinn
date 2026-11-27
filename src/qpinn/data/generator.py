"""Оркестрация одного прогона: transfer+quench FEM -> имитатор АСУТП -> файлы -> запись.

«Время переноса» моделируется воздушным охлаждением (h≈air) перед закалкой.
Детерминировано: фиксированные seed (DOE + acquisition) дают идентичные файлы.
"""

from __future__ import annotations

import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from ..physics.boiling_zones import htc_by_z, load_boiling_zones
from ..physics.config import celsius_to_kelvin, load_htc, load_material, project_root
from ..physics.htc import heat_transfer_coefficient
from ..solver.fem_solver import FEMSolver
from .acquisition import simulate_acquisition
from .doe import RunSpec
from .storage import write_fields_zarr, write_sensors_parquet
from ..contracts.checks import (
    check_energy_balance, check_maximum_principle, check_phase_fractions, compute_checksum,
)

_R = 5e-3
_L = 100e-3


def git_hash() -> str:
    """Короткий git hash рабочей копии (+'-dirty' при незакоммиченных изменениях)."""
    try:
        root = project_root()
        h = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(root), "status", "--porcelain"],
                               capture_output=True, text=True).stdout.strip()
        return h + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def _htc_callable(run: RunSpec):
    """h(z, Ts, Tb) для сценария (равномерная среда или зоны) с масштабом htc_scale."""
    if run.zonal:
        zones = load_boiling_zones()
        base = lambda z, Ts, Tb: htc_by_z(z, Ts, Tb, zones)
    else:
        params = load_htc()[run.medium]
        base = lambda z, Ts, Tb: heat_transfer_coefficient(Ts, Tb, params)
    s = run.htc_scale
    return lambda z, Ts, Tb: s * np.asarray(base(z, Ts, Tb), dtype=float)


def _maybe_write_db(rec: dict, sensor_df, sensors) -> None:
    """Аддитивно записать прогон в TimescaleDB; при ошибке — предупреждение, не падение."""
    try:
        from ..registry import timescale
        if not timescale.db_enabled():
            return
        timescale.write_generated_run(rec, sensor_df, sensors)
    except Exception as exc:  # noqa: BLE001
        print(f"[{rec.get('run_id', '?')}] БД: предупреждение — прогон не записан ({exc})")


def generate_run(run: RunSpec, doe: dict, data_dir: str | Path, material=None,
                 field_hz_override: float | None = None, db_write: bool | None = None) -> dict:
    """Выполнить один прогон и записать файлы. Вернуть запись каталога (dict).

    ``db_write``: None — по окружению (QPINN_DB_DSN), False — не писать в БД.
    """
    design = doe["design"]
    nr, nz = int(design["mesh"]["nr"]), int(design["mesh"]["nz"])
    duration = float(design["duration_s"])
    air_h = float(doe["storage"]["air_h_w_m2k"])
    if field_hz_override is not None:
        field_hz = float(field_hz_override)
    else:
        field_hz = float(doe["sampling"]["field_hz_nominal"] if run.nominal else doe["sampling"]["field_hz_all"])
    sensors = doe["sensors"]
    sensor_points = [[s["r_m"], s["z_m"]] for s in sensors]
    T0_K = celsius_to_kelvin(run.T0_C)
    bath_K = celsius_to_kelvin(run.bath_C)
    mat = material or load_material()

    # фаза переноса (воздух)
    tr = FEMSolver(R=_R, L=_L, nr=nr, nz=nz, T0=T0_K, T_bath=293.15, material=mat,
                   htc=lambda z, Ts, Tb: air_h, adiabatic_ends=True)
    if run.transfer_s > 1e-9:
        tr.solve(t_end=run.transfer_s, field_hz=1.0)

    # фаза закалки (среда/зоны)
    q = FEMSolver(R=_R, L=_L, nr=nr, nz=nz, T0=T0_K, T_bath=bath_K, material=mat,
                  htc=_htc_callable(run), adiabatic_ends=True,
                  initial_T=tr.T, initial_f_p=tr.f_p, initial_f_m=tr.f_m, initial_S=tr.S)
    E0 = q.conserved_energy()
    res = q.solve(t_end=duration, field_hz=field_hz, sensor_points=sensor_points, sensor_hz=10.0)
    check_energy_balance(res.energy_out, E0, q.conserved_energy())
    check_maximum_principle(res.T, T_min=bath_K, T_max=T0_K)
    check_phase_fractions(res.pearlite, res.martensite, res.austenite)

    # имитатор АСУТП
    measured, _gap = simulate_acquisition(res.sensor_times, res.sensor_T - 273.15, run.noise_sigma_C, run.seed)
    df = pd.DataFrame({"time_s": res.sensor_times.astype("float32")})
    for k, s in enumerate(sensors):
        df[s["name"] + "_C"] = measured[k].astype("float32")

    data_dir = Path(data_dir)
    sensor_path = data_dir / "sensors" / f"{run.run_id}.parquet"
    write_sensors_parquet(df, sensor_path)

    fields = {"T": res.T - 273.15, "pearlite": res.pearlite,
              "martensite": res.martensite, "austenite": res.austenite}
    field_path = data_dir / "fields" / f"{run.run_id}.zarr"
    write_fields_zarr(field_path, res.times, res.nodes, res.triangles, fields)

    rec = {
        "run_id": run.run_id, "scenario": run.scenario, "medium": run.medium,
        "zonal": run.zonal, "bath_C": run.bath_C, "T0_C": run.T0_C,
        "transfer_s": run.transfer_s, "htc_scale": run.htc_scale,
        "noise_sigma_C": run.noise_sigma_C, "nominal": run.nominal, "seed": run.seed,
        "sensor_path": str(sensor_path.relative_to(data_dir)).replace("\\", "/"),
        "field_path": str(field_path.relative_to(data_dir)).replace("\\", "/"),
        "checksum": compute_checksum(sensor_path, fields),
        "git_hash": git_hash(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }
    if db_write is not False:
        _maybe_write_db(rec, df, sensors)
    return rec
