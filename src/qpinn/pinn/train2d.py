"""Обучение 2D-осесимметричной PINN (r,z,t) на зональных сценариях + оценка."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..physics.config import load_yaml, project_root
from . import losses2d as L2
from .data import sensor_positions
from .data2d import load_training_data_2d
from .losses import LossBundle
from .model import PINN
from .train import _prop_tensors


def _cfg_from_data(data):
    return {"R": data["R"], "L": data["L"], "t_end": data["t_end"], "T0": data["T0"], "bath": data["bath"]}


def _to_t(a, device):
    return torch.tensor(np.asarray(a, dtype=float), dtype=torch.float64, device=device)


def _sample(scfg, data, device, rng):
    R, L, t_end = data["R"], data["L"], data["t_end"]
    p = float(scfg.get("time_power", 2.0))

    def u(lo, hi, n):
        return torch.tensor(rng.uniform(lo, hi, n), dtype=torch.float64, device=device)

    n_half = int(scfg["bc_ends"]) // 2
    return dict(
        r_pde=u(1e-4 * R, R, int(scfg["pde"])), z_pde=u(0.0, L, int(scfg["pde"])),
        t_pde=t_end * u(0.0, 1.0, int(scfg["pde"])) ** p,
        r_ic=u(0.0, R, int(scfg["ic"])), z_ic=u(0.0, L, int(scfg["ic"])),
        z_bc=u(0.0, L, int(scfg["bc_lateral"])), t_bc=t_end * u(0.0, 1.0, int(scfg["bc_lateral"])) ** p,
        r_e0=u(0.0, R, n_half), t_e0=t_end * u(0.0, 1.0, n_half) ** p,
        r_eL=u(0.0, R, int(scfg["bc_ends"]) - n_half),
        t_eL=t_end * u(0.0, 1.0, int(scfg["bc_ends"]) - n_half) ** p,
    )


def _q_vals(data, r, z, t):
    pts = np.column_stack([t.detach().cpu().numpy(), r.detach().cpu().numpy(), z.detach().cpu().numpy()])
    q = np.asarray(data["q_interp"](pts))
    return torch.tensor(np.ascontiguousarray(q), dtype=torch.float64, device=r.device)


def _sensor_points(data, device):
    nt = data["sensor_time"].size
    ns = data["sensor_r"].size
    r = np.concatenate([np.full(nt, data["sensor_r"][k]) for k in range(ns)])
    z = np.concatenate([np.full(nt, data["sensor_z"][k]) for k in range(ns)])
    t = np.tile(data["sensor_time"], ns)
    return _to_t(r, device), _to_t(z, device), _to_t(t, device), _to_t(data["sensor_T"].reshape(-1), device)


def _field_points(data, n, rng):
    r = rng.uniform(0.0, data["R"], n)
    z = rng.uniform(0.0, data["L"], n)
    t = rng.uniform(0.0, data["t_end"], n)
    T = np.asarray(data["T_interp"](np.column_stack([t, r, z])))
    return r, z, t, T


def _losses(model, data, prop, cfg, scfg, pts, rng, device):
    q_vals = _q_vals(data, pts["r_pde"], pts["z_pde"], pts["t_pde"])
    r_s, z_s, t_s, T_s = _sensor_points(data, device)
    r_f, z_f, t_f, T_f = _field_points(data, int(scfg["field_snapshots"]), rng)
    r_d = torch.cat([r_s, _to_t(r_f, device)])
    z_d = torch.cat([z_s, _to_t(z_f, device)])
    t_d = torch.cat([t_s, _to_t(t_f, device)])
    T_d = torch.cat([T_s, _to_t(T_f, device)])
    return {
        "pde": L2.pde_loss_2d(model, pts["r_pde"], pts["z_pde"], pts["t_pde"], q_vals, prop, cfg),
        "ic": L2.ic_loss_2d(model, pts["r_ic"], pts["z_ic"], cfg),
        "bc_lat": L2.bc_lateral_loss(model, pts["z_bc"], pts["t_bc"], data["zones"], prop, cfg),
        "bc_ends": L2.bc_ends_loss(model, pts["r_e0"], pts["t_e0"], 0.0, cfg)
                   + L2.bc_ends_loss(model, pts["r_eL"], pts["t_eL"], data["L"], cfg),
        "data": L2.data_loss_2d(model, r_d, z_d, t_d, T_d, cfg),
    }


def train_2d(scenario="zonal_water_40", epochs=None, lr=None, data_dir=None, device=None,
             config=None, checkpoint_dir=None):
    """Обучить 2D-PINN на номинале зонального сценария -> (model, cfg, history, info)."""
    cfg_yaml = config or load_yaml("configs/pinn_2d.yaml")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ncfg, scfg, lcfg, tcfg = cfg_yaml["network"], cfg_yaml["sampling"], cfg_yaml["losses"], cfg_yaml["training"]
    seed = int(tcfg.get("seed", 0))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    data = load_training_data_2d(scenario, data_dir)
    cfg = _cfg_from_data(data)
    prop = _prop_tensors(data["material"], device)
    epochs = int(epochs if epochs is not None else tcfg["epochs"])
    lr = float(lr if lr is not None else tcfg["lr"])
    lr_final = float(tcfg["lr_final"])
    lbfgs_iters = int(tcfg.get("lbfgs_iters", 0))
    resample_every = max(1, int(scfg["resample_every"]))
    balance_every = max(1, int(lcfg.get("balance_every", 100)))
    ckpt_every = max(1, int(tcfg.get("checkpoint_every", 250)))

    model = PINN(int(ncfg["hidden"]), int(ncfg["layers"]), 3).double().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr_final)
    bundle = LossBundle(lcfg["base_weights"], lcfg.get("adaptive", True))
    ck_dir = Path(checkpoint_dir) if checkpoint_dir else project_root() / "checkpoints"
    ck_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ck_dir / f"pinn2d_{scenario}.pt"

    keys = ("total", "pde", "ic", "bc_lat", "bc_ends", "data")
    history = {k: [] for k in keys}
    pts = None
    t_start = time.time()
    for epoch in range(epochs):
        if epoch % resample_every == 0:
            pts = _sample(scfg, data, device, rng)
        losses = _losses(model, data, prop, cfg, scfg, pts, rng, device)
        if epoch % balance_every == 0:
            bundle.balance(list(model.parameters()), losses)
        total, _ = bundle.total(losses)
        opt.zero_grad()
        total.backward()
        opt.step()
        sched.step()
        history["total"].append(float(total.detach()))
        for k in ("pde", "ic", "bc_lat", "bc_ends", "data"):
            history[k].append(float(losses[k].detach()))
        if (epoch + 1) % ckpt_every == 0 or epoch == epochs - 1:
            torch.save({"model": model.state_dict(), "cfg": cfg, "config": cfg_yaml, "epoch": epoch}, ckpt_path)

    if lbfgs_iters > 0:
        opt2 = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=lbfgs_iters, line_search_fn="strong_wolfe",
                                 tolerance_grad=1e-12, tolerance_change=1e-14)

        def closure():
            opt2.zero_grad()
            cur = _losses(model, data, prop, cfg, scfg, pts, rng, device)
            tot, _ = bundle.total(cur)
            tot.backward()
            return tot

        opt2.step(closure)
        cur = _losses(model, data, prop, cfg, scfg, pts, rng, device)
        tot, _ = bundle.total(cur)
        history["total"].append(float(tot.detach()))
        for k in ("pde", "ic", "bc_lat", "bc_ends", "data"):
            history[k].append(float(cur[k].detach()))
        torch.save({"model": model.state_dict(), "cfg": cfg, "config": cfg_yaml, "epoch": epochs}, ckpt_path)

    model.eval()
    info = {"scenario": scenario, "epochs": epochs, "lbfgs_iters": lbfgs_iters,
            "seconds": time.time() - t_start, "checkpoint": str(ckpt_path),
            "loss_first": history["total"][0], "loss_last": history["total"][-1]}
    return model, cfg, history, info


def predict_numpy_2d(model, r, z, t, cfg, device):
    model.eval()
    with torch.no_grad():
        T = L2.predict_T_2d(model, _to_t(r, device), _to_t(z, device), _to_t(t, device), cfg)
    return T.detach().cpu().numpy()


def field_l2(model, cfg, data, device, n=30000, seed=0):
    """Относительная L2-ошибка поля PINN vs FEM (нормировано на диапазон охлаждения)."""
    rng = np.random.default_rng(seed)
    r = rng.uniform(0.0, data["R"], n)
    z = rng.uniform(0.0, data["L"], n)
    t = rng.uniform(0.0, data["t_end"], n)
    Tf = np.asarray(data["T_interp"](np.column_stack([t, r, z])))
    Tp = predict_numpy_2d(model, r, z, t, cfg, device)
    return float(np.linalg.norm(Tp - Tf) / np.linalg.norm(Tf - cfg["bath"]))


def evaluate_2d(model, cfg, scenario, data_dir=None, device=None):
    """MAE на датчиках по всем прогонам сценария -> (DataFrame, summary)."""
    from ..registry.catalog import load_manifest, load_sensors
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    man = load_manifest(data_dir)
    runs = man[man["scenario"] == scenario] if man is not None and len(man) else None
    if runs is None or len(runs) == 0:
        raise FileNotFoundError(f"нет прогонов сценария {scenario}")
    pos = sensor_positions(scenario)
    rows = []
    for _, rec in runs.iterrows():
        sens = load_sensors(rec["run_id"], data_dir)
        stime = np.asarray(sens["time_s"].values, dtype=float)
        vc = [c for c in sens.columns if c != "time_s"]
        T_true = np.vstack([np.asarray(sens[c].values, dtype=float) for c in vc]) + 273.15
        ns = len(pos)
        r = np.concatenate([np.full(stime.size, pos[k][0]) for k in range(ns)])
        z = np.concatenate([np.full(stime.size, pos[k][1]) for k in range(ns)])
        t = np.tile(stime, ns)
        Tp = predict_numpy_2d(model, r, z, t, cfg, device)
        mae = float(np.mean(np.abs(Tp - T_true.flatten())))
        rows.append({"run_id": rec["run_id"], "nominal": bool(rec.get("nominal", False)), "MAE_C": mae})
    df = pd.DataFrame(rows)
    summary = {"n": int(len(df)), "mean_C": float(df["MAE_C"].mean()),
               "std_C": float(df["MAE_C"].std(ddof=0)) if len(df) > 1 else 0.0}
    return df, summary


def load_model_2d(scenario: str = "zonal_water_40", checkpoint_dir=None, device=None):
    """Загрузить чекпоинт 2D-PINN -> (model, cfg)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = Path(checkpoint_dir or (project_root() / "checkpoints")) / f"pinn2d_{scenario}.pt"
    blob = torch.load(ck, map_location=device, weights_only=False)
    ncfg = blob["config"]["network"]
    model = PINN(int(ncfg["hidden"]), int(ncfg["layers"]), 3).double().to(device)
    model.load_state_dict(blob["model"])
    model.eval()
    return model, blob["cfg"]
