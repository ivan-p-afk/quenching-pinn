"""Оценка PINN: MAE на датчиках по прогонам сценария (таблица робастности)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

from .data import sensor_positions
from .losses import predict_T


def predict_numpy(model, r, t, cfg, device):
    """Инференс PINN: numpy-массивы (r,t) -> T (К)."""
    model.eval()
    with torch.no_grad():
        rt = torch.tensor(np.asarray(r, dtype=float), dtype=torch.float64, device=device)
        tt = torch.tensor(np.asarray(t, dtype=float), dtype=torch.float64, device=device)
        T = predict_T(model, rt, tt, cfg)
    return T.detach().cpu().numpy()


def evaluate_scenario(model, cfg, scenario: str, data_dir=None, device=None):
    """MAE PINN на датчиках для всех прогонов сценария -> (DataFrame, summary)."""
    from ..registry.catalog import load_manifest, load_sensors
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    man = load_manifest(data_dir)
    if man is None or "scenario" not in man:
        raise FileNotFoundError("манифест каталога пуст (сгенерируйте данные)")
    runs = man[man["scenario"] == scenario]
    if len(runs) == 0:
        raise FileNotFoundError(f"нет прогонов сценария {scenario}")
    r_vals = np.array([p[0] for p in sensor_positions(scenario)], dtype=float)  # r датчиков (м)
    rows = []
    for _, rec in runs.iterrows():
        sens = load_sensors(rec["run_id"], data_dir)
        stime = np.asarray(sens["time_s"].values, dtype=float)
        value_cols = [c for c in sens.columns if c != "time_s"]
        T_true = np.vstack([np.asarray(sens[c].values, dtype=float) for c in value_cols]) + 273.15
        r = np.concatenate([np.full(stime.size, rv) for rv in r_vals])
        t = np.tile(stime, len(r_vals))
        T_pred = predict_numpy(model, r, t, cfg, device)
        mae = float(np.mean(np.abs(T_pred - T_true.flatten())))
        rows.append({"run_id": rec["run_id"], "nominal": bool(rec.get("nominal", False)), "MAE_C": mae})
    df = pd.DataFrame(rows)
    summary = {"n": int(len(df)), "mean_C": float(df["MAE_C"].mean()),
               "std_C": float(df["MAE_C"].std(ddof=0)) if len(df) > 1 else 0.0}
    return df, summary
