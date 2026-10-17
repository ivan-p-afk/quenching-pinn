"""Обучение PINN: Adam (косинус LR) + L-BFGS, адаптивные веса, random/Sobol сэмплинг."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

from ..physics.config import load_yaml, project_root
from . import losses as L
from .data import load_training_data
from .model import PINN


def _prop_tensors(material, device) -> dict:
    """Опорные точки λ(T), c_p(T) и ρ как torch-тензоры (float64)."""
    t = lambda a: torch.tensor(np.asarray(a, dtype=float), dtype=torch.float64, device=device)
    return {
        "lam_x": t(material.lambda_curve.x), "lam_y": t(material.lambda_curve.y),
        "cp_x": t(material.cp_curve.x), "cp_y": t(material.cp_curve.y),
        "rho": float(material.density),
    }


def _sample_pde(scfg, R, t_end, device, rng):
    """Коллокация (r,t); ``time_power>1`` сгущает точки к раннему времени (быстрый фронт)."""
    p = float(scfg.get("time_power", 1.0))
    u = lambda lo, hi, n: torch.tensor(rng.uniform(lo, hi, n), dtype=torch.float64, device=device)
    return u(1e-4 * R, R, scfg["pde"]), t_end * u(0.0, 1.0, scfg["pde"]) ** p


def _sample_ic(scfg, R, device, rng):
    return torch.tensor(rng.uniform(0.0, R, scfg["ic"]), dtype=torch.float64, device=device)


def _sample_bc(scfg, t_end, device, rng):
    """ГУ-точки по времени; ``time_power>1`` сгущает к раннему времени."""
    p = float(scfg.get("time_power", 1.0))
    u = torch.tensor(rng.uniform(0.0, 1.0, scfg["bc"]), dtype=torch.float64, device=device)
    return t_end * u ** p


def _data_points(data, device):
    n = data["sensor_time"].size
    r = np.concatenate([np.full(n, data["sensor_r"][0]), np.full(n, data["sensor_r"][1])])
    t = np.tile(data["sensor_time"], 2)
    T = data["sensor_T"].flatten()
    to = lambda a: torch.tensor(np.asarray(a, dtype=float), dtype=torch.float64, device=device)
    return to(r), to(t), to(T)


def _q_vals(data, r, t):
    pts = np.column_stack([t.detach().cpu().numpy(), r.detach().cpu().numpy()])
    q = np.asarray(data["q_interp"](pts))
    return torch.tensor(np.ascontiguousarray(q), dtype=torch.float64, device=r.device)


def _losses(model, data, prop, cfg, pts):
    r_pde, t_pde, q_vals, r_ic, t_bc, r_data, t_data, T_data = pts
    return {
        "pde": L.pde_loss(model, r_pde, t_pde, q_vals, prop, cfg),
        "ic": L.ic_loss(model, r_ic, cfg),
        "bc": L.bc_loss(model, t_bc, data, prop, cfg),
        "data": L.data_loss(model, r_data, t_data, T_data, cfg),
    }


def _record(history, losses, total):
    history["total"].append(float(total.detach()))
    for k in ("pde", "ic", "bc", "data"):
        history[k].append(float(losses[k].detach()))


def train(scenario: str = "oil_20", epochs=None, lr=None, data_dir=None, device=None,
          config=None, checkpoint_dir=None):
    """Обучить PINN на run00 сценария. Возвращает (model, cfg, history, info)."""
    cfg_yaml = config or load_yaml("configs/pinn.yaml")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ncfg, scfg = cfg_yaml["network"], cfg_yaml["sampling"]
    lcfg, tcfg = cfg_yaml["losses"], cfg_yaml["training"]
    seed = int(tcfg.get("seed", 0))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    data = load_training_data(scenario, data_dir)
    cfg = {"R": data["R"], "t_end": data["t_end"], "T0": data["T0"], "bath": data["bath"]}
    prop = _prop_tensors(data["material"], device)

    epochs = int(epochs if epochs is not None else tcfg["epochs"])
    lr = float(lr if lr is not None else tcfg["lr"])
    lr_final = float(tcfg["lr_final"])
    lbfgs_iters = int(tcfg.get("lbfgs_iters", 0))
    resample_every = max(1, int(scfg["resample_every"]))
    ckpt_every = max(1, int(tcfg["checkpoint_every"]))

    model = PINN(ncfg["hidden"], ncfg["layers"], int(ncfg.get("in_features", 2))).double().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr_final)
    bundle = L.LossBundle(lcfg["base_weights"], lcfg.get("adaptive", True))
    balance_every = max(1, int(lcfg.get("balance_every", 100)))
    r_data, t_data, T_data = _data_points(data, device)

    ck_dir = Path(checkpoint_dir) if checkpoint_dir else project_root() / "checkpoints"
    ck_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ck_dir / f"pinn_{scenario}.pt"

    history = {k: [] for k in ("total", "pde", "ic", "bc", "data")}
    pts = None
    t_start = time.time()
    for epoch in range(epochs):
        if epoch % resample_every == 0:
            r_pde, t_pde = _sample_pde(scfg, cfg["R"], cfg["t_end"], device, rng)
            q_vals = _q_vals(data, r_pde, t_pde)
            pts = (r_pde, t_pde, q_vals, _sample_ic(scfg, cfg["R"], device, rng),
                   _sample_bc(scfg, cfg["t_end"], device, rng), r_data, t_data, T_data)
        losses = _losses(model, data, prop, cfg, pts)
        if epoch % balance_every == 0:
            bundle.balance(model, losses)
        total, _ = bundle.total(losses)
        opt.zero_grad()
        total.backward()
        opt.step()
        sched.step()
        _record(history, losses, total)
        if (epoch + 1) % ckpt_every == 0 or epoch == epochs - 1:
            torch.save({"model": model.state_dict(), "cfg": cfg, "config": cfg_yaml,
                        "epoch": epoch}, ckpt_path)

    if lbfgs_iters > 0:
        opt2 = torch.optim.LBFGS(model.parameters(), lr=0.5, max_iter=lbfgs_iters,
                                 line_search_fn="strong_wolfe", tolerance_grad=1e-12,
                                 tolerance_change=1e-14)
        def closure():
            opt2.zero_grad()
            losses = _losses(model, data, prop, cfg, pts)
            total, _ = bundle.total(losses)
            total.backward()
            return total
        opt2.step(closure)
        losses = _losses(model, data, prop, cfg, pts)
        total, _ = bundle.total(losses)
        _record(history, losses, total)
        torch.save({"model": model.state_dict(), "cfg": cfg, "config": cfg_yaml, "epoch": epochs},
                   ckpt_path)

    model.eval()
    info = {"scenario": scenario, "epochs": epochs, "lbfgs_iters": lbfgs_iters,
            "seconds": time.time() - t_start, "checkpoint": str(ckpt_path),
            "loss_first": history["total"][0], "loss_last": history["total"][-1]}
    return model, cfg, history, info


def load_model(scenario: str = "oil_20", checkpoint_dir=None, device=None):
    """Загрузить чекпоинт PINN -> (model, cfg)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ck = Path(checkpoint_dir or (project_root() / "checkpoints")) / f"pinn_{scenario}.pt"
    blob = torch.load(ck, map_location=device, weights_only=False)
    ncfg = blob["config"]["network"]
    model = PINN(ncfg["hidden"], ncfg["layers"], int(ncfg.get("in_features", 2))).double().to(device)
    model.load_state_dict(blob["model"])
    model.eval()
    return model, blob["cfg"]
