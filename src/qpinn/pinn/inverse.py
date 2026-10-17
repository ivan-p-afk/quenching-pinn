"""Обратная задача (M5): идентификация кривой теплоотдачи h(T) по датчикам.

Обучаемые параметры кривой кипения (nn.Parameter в лог-шкале относительно
номинала) восстанавливаются совместно с полем температуры (прямая PINN),
используя ТОЛЬКО датчик в центре (r=0). Датчик T_mid (r=4 мм ≈ 1 мм от
поверхности) — holdout, в лосс не входит.
"""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from ..physics.config import load_htc, load_yaml
from ..registry.catalog import get_run
from . import losses as L
from .data import load_training_data
from .model import PINN
from .train import _prop_tensors, _q_vals, _sample_bc, _sample_ic, _sample_pde

# обучаемые параметры кривой кипения (по умолчанию все 5)
ALL_KEYS = ("film.h", "nucleate.h_peak", "nucleate.dT_peak", "convection.coef", "transition.dT_mid")


def _pkey(key: str) -> str:
    return key.replace(".", "_")


class TrainableHTC(nn.Module):
    """Кривая кипения h(T_s) с обучаемыми параметрами.

    Параметры хранятся в лог-шкале: θ_k (init 0), p_k = p_k^ном · exp(clamp(θ_k,−2,2)).
    Это держит θ ~ O(1) и гарантирует положительность. Фиксированы:
    transition.width, nucleate.width, convection.eps.
    """

    def __init__(self, base_params, trainable=ALL_KEYS) -> None:
        super().__init__()
        nominal = {
            "film.h": float(base_params.film.h),
            "nucleate.h_peak": float(base_params.nucleate.h_peak),
            "nucleate.dT_peak": float(base_params.nucleate.dT_peak),
            "convection.coef": float(base_params.convection.coef),
            "transition.dT_mid": float(base_params.transition.dT_mid),
        }
        self.trainable_keys = [k for k in trainable if k in nominal]
        self.register_buffer("tr_width", torch.tensor(float(base_params.transition.width), dtype=torch.float64))
        self.register_buffer("nuc_width", torch.tensor(float(base_params.nucleate.width), dtype=torch.float64))
        self.register_buffer("conv_eps", torch.tensor(float(base_params.convection.eps), dtype=torch.float64))
        self.theta = nn.ParameterDict({
            _pkey(k): nn.Parameter(torch.zeros((), dtype=torch.float64)) for k in self.trainable_keys
        })
        self._nominal = {k: nominal[k] for k in self.trainable_keys}
        self._fixed = {k: nominal[k] for k in nominal if k not in self.trainable_keys}

    def _val(self, key):
        pk = _pkey(key)
        if pk in self.theta:
            return self._nominal[key] * torch.exp(torch.clamp(self.theta[pk], -2.0, 2.0))
        return torch.tensor(self._fixed[key], dtype=torch.float64, device=self.tr_width.device)

    def forward(self, T_s, T_bath):
        dT = torch.clamp(T_s - T_bath, min=0.0)
        coef = self._val("convection.coef")
        smooth = torch.sqrt(dT**2 + self.conv_eps**2)
        h_conv = coef * smooth**0.25
        h_film = self._val("film.h") * torch.ones_like(dT)
        w = torch.sigmoid((dT - self._val("transition.dT_mid")) / self.tr_width)
        baseline = h_conv + (h_film - h_conv) * w
        h_nuc = self._val("nucleate.h_peak") * torch.exp(-(((dT - self._val("nucleate.dT_peak")) / self.nuc_width) ** 2))
        return baseline + h_nuc

    def ratios(self) -> dict:
        """Восстановленные множители exp(θ) относительно номинала."""
        return {k: float(torch.exp(torch.clamp(self.theta[_pkey(k)], -2.0, 2.0)).detach())
                for k in self.trainable_keys}


def recover_params(htc: TrainableHTC) -> dict:
    """Восстановленные значения параметров (в исходных единицах)."""
    out = dict(htc._fixed)
    for k in htc.trainable_keys:
        out[k] = float(htc._val(k).detach())
    return out


def true_params(medium: str, htc_scale: float = 1.0) -> dict:
    """Истинные параметры прогона: h-уровни × htc_scale; позиции ΔT — без масштаба."""
    p = load_htc()[medium]
    return {
        "film.h": float(p.film.h) * htc_scale,
        "nucleate.h_peak": float(p.nucleate.h_peak) * htc_scale,
        "nucleate.dT_peak": float(p.nucleate.dT_peak),
        "convection.coef": float(p.convection.coef) * htc_scale,
        "transition.dT_mid": float(p.transition.dT_mid),
    }


def _inv_losses(model, data, prop, cfg, pts, h_fn, bc_scale):
    r_pde, t_pde, q_vals, r_ic, t_bc, r_c, t_c, T_c = pts
    return {
        "pde": L.pde_loss(model, r_pde, t_pde, q_vals, prop, cfg),
        "ic": L.ic_loss(model, r_ic, cfg),
        "bc": L.bc_loss(model, t_bc, data, prop, cfg, h_fn=h_fn, bc_scale=bc_scale),
        "data": L.data_loss(model, r_c, t_c, T_c, cfg),
    }


def run_inverse(run_id: str, data_dir=None, device=None, config=None) -> dict:
    """Инверсия HTC для одного прогона (обучение только по центру r=0).

    Возвращает dict: recovered, true, ratios, holdout_mae_C, history, model, htc.
    """
    cfg_yaml = config or load_yaml("configs/inverse.yaml")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ncfg = cfg_yaml["network"]
    lcfg, tcfg = cfg_yaml["losses"], cfg_yaml["training"]
    seed = int(tcfg.get("seed", 0))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)

    rec = get_run(run_id, data_dir)
    if rec is None:
        raise FileNotFoundError(f"нет прогона {run_id} (сгенерируйте: generate_data.py)")
    scfg = dict(cfg_yaml["sampling"])
    scfg["time_power"] = float(dict(scfg.get("time_power_by_medium", {})).get(
        rec["medium"], scfg.get("time_power", 1.0)))

    data = load_training_data(run_id=run_id, data_dir=data_dir)
    cfg = {"R": data["R"], "t_end": data["t_end"], "T0": data["T0"], "bath": data["bath"]}
    prop = _prop_tensors(data["material"], device)

    htc = TrainableHTC(data["htc"], trainable=cfg_yaml.get("trainable", ALL_KEYS)).double().to(device)
    h_fn = lambda Ts: htc(Ts, cfg["bath"])
    bc_scale = data["htc"].nucleate.h_peak * (cfg["T0"] - cfg["bath"])

    model = PINN(ncfg["hidden"], ncfg["layers"]).double().to(device)
    all_params = list(model.parameters()) + list(htc.parameters())
    lr, lr_final = float(tcfg["lr"]), float(tcfg["lr_final"])
    epochs, lbfgs_iters = int(tcfg["epochs"]), int(tcfg.get("lbfgs_iters", 0))
    resample_every = max(1, int(scfg["resample_every"]))
    balance_every = max(1, int(lcfg.get("balance_every", 100)))

    opt = torch.optim.Adam(all_params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr_final)
    bundle = L.LossBundle(lcfg["base_weights"], lcfg.get("adaptive", True))

    to_t = lambda a: torch.tensor(np.asarray(a, dtype=float), dtype=torch.float64, device=device)
    nt = data["sensor_time"].size
    r_c, t_c, T_c = to_t(np.full(nt, data["sensor_r"][0])), to_t(data["sensor_time"]), to_t(data["sensor_T"][0])
    q_zero = not bool(cfg_yaml.get("use_phase_source", True))

    history = {"total": [], "pde": [], "ic": [], "bc": [], "data": []}
    pts = None
    t_start = time.time()
    for epoch in range(epochs):
        if epoch % resample_every == 0:
            r_pde, t_pde = _sample_pde(scfg, cfg["R"], cfg["t_end"], device, rng)
            q_vals = _q_vals(data, r_pde, t_pde)
            if q_zero:
                q_vals = torch.zeros_like(q_vals)
            pts = (r_pde, t_pde, q_vals, _sample_ic(scfg, cfg["R"], device, rng),
                   _sample_bc(scfg, cfg["t_end"], device, rng), r_c, t_c, T_c)
        losses = _inv_losses(model, data, prop, cfg, pts, h_fn, bc_scale)
        if epoch % balance_every == 0:
            bundle.balance(all_params, losses)
        total, _ = bundle.total(losses)
        opt.zero_grad()
        total.backward()
        opt.step()
        sched.step()
        history["total"].append(float(total.detach()))
        for k in ("pde", "ic", "bc", "data"):
            history[k].append(float(losses[k].detach()))

    if lbfgs_iters > 0:
        opt2 = torch.optim.LBFGS(all_params, lr=0.5, max_iter=lbfgs_iters, line_search_fn="strong_wolfe",
                                 tolerance_grad=1e-12, tolerance_change=1e-14)

        def closure():
            opt2.zero_grad()
            cur = _inv_losses(model, data, prop, cfg, pts, h_fn, bc_scale)
            total, _ = bundle.total(cur)
            total.backward()
            return total

        opt2.step(closure)

    model.eval()
    with torch.no_grad():
        r_m = to_t(np.full(nt, data["sensor_r"][1]))
        t_m = to_t(data["sensor_time"])
        T_pred_mid = L.predict_T(model, r_m, t_m, cfg)
        holdout_mae = float(torch.mean(torch.abs(T_pred_mid - to_t(data["sensor_T"][1]))).detach())

    recovered = recover_params(htc)
    return {
        "run_id": run_id,
        "medium": rec["medium"],
        "htc_scale": float(rec["htc_scale"]),
        "recovered": recovered,
        "true": true_params(rec["medium"], float(rec["htc_scale"])),
        "ratios": htc.ratios(),
        "holdout_mae_C": holdout_mae,
        "history": history,
        "model": model,
        "htc": htc,
        "seconds": time.time() - t_start,
    }
