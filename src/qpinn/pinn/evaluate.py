"""Оценка PINN: MAE на датчиках по прогонам сценария (таблица робастности)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch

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
    rows = []
    for _, rec in runs.iterrows():
        sens = load_sensors(rec["run_id"], data_dir)
        stime = np.asarray(sens["time_s"].values, dtype=float)
        T_true = np.vstack([sens["T_center_C"].values, sens["T_mid_C"].values]).astype(float) + 273.15
        r = np.concatenate([np.zeros(stime.size), np.full(stime.size, 0.004)])
        t = np.tile(stime, 2)
        T_pred = predict_numpy(model, r, t, cfg, device)
        mae = float(np.mean(np.abs(T_pred - T_true.flatten())))
        rows.append({"run_id": rec["run_id"], "nominal": bool(rec.get("nominal", False)), "MAE_C": mae})
    df = pd.DataFrame(rows)
    summary = {"n": int(len(df)), "mean_C": float(df["MAE_C"].mean()),
               "std_C": float(df["MAE_C"].std(ddof=0)) if len(df) > 1 else 0.0}
    return df, summary
