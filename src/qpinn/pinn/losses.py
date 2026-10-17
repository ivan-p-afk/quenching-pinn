"""Лоссы PINN: невязка PDE (1D-радиальная), НУ, ГУ (кипение), данные датчиков.

PDE умножено на r (устраняет 1/r-сингулярность и задаёт симметрию на оси r=0).
λ(T), c_p(T) — torch-дифференцируемая кусочно-линейная интерполяция по кривым
материала. q_фаз(r,t) — известный источник из FEM. Веса — EMA-балансировка.
Единицы: T — К, r — м, t — с, q — Вт/м³.
"""

from __future__ import annotations

import torch


def pde_linear(T, xp, fp):
    """Кусочно-линейная интерполяция (значение, наклон), дифференцируема по T."""
    idx = torch.searchsorted(xp, T.contiguous()) - 1
    idx = idx.clamp(0, xp.numel() - 2)
    x0, x1 = xp[idx], xp[idx + 1]
    y0, y1 = fp[idx], fp[idx + 1]
    slope = (y1 - y0) / (x1 - x0)
    return y0 + slope * (T - x0), slope


def predict_T(model, r, t, cfg):
    """Физическая T(r,t) = bath + net(r/R, t/t_end)·(T0−bath)."""
    return cfg["bath"] + model(r / cfg["R"], t / cfg["t_end"]) * (cfg["T0"] - cfg["bath"])


def _grad(y, x):
    return torch.autograd.grad(y, x, grad_outputs=torch.ones_like(y), create_graph=True)[0]


def _htc_torch(T_s, T_bath, params):
    """Кривая кипения h(T_s − T_bath) на torch (дифференцируема): режимы из htc.py."""
    dT = torch.clamp(T_s - T_bath, min=0.0)
    eps = params.convection.eps
    smooth = torch.sqrt(dT**2 + eps**2)
    h_conv = params.convection.coef * smooth**0.25
    h_film = torch.full_like(dT, params.film.h)
    w = torch.sigmoid((dT - params.transition.dT_mid) / params.transition.width)
    baseline = h_conv + (h_film - h_conv) * w
    n = params.nucleate
    return baseline + n.h_peak * torch.exp(-(((dT - n.dT_peak) / n.width) ** 2))


def pde_loss(model, r, t, q_vals, prop, cfg):
    """Невязка r·ρc_p·T_t − λ(r·T_rr+T_r) − r·λ'·T_r² − r·q_фаз = 0 (нормированная)."""
    r = r.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    T = predict_T(model, r, t, cfg)
    T_t, T_r = _grad(T, t), _grad(T, r)
    T_rr = _grad(T_r, r)
    lam, dlam = pde_linear(T, prop["lam_x"], prop["lam_y"])
    cp, _ = pde_linear(T, prop["cp_x"], prop["cp_y"])
    rho = prop["rho"]
    res = r * rho * cp * T_t - lam * (r * T_rr + T_r) - r * dlam * T_r**2 - r * q_vals
    scale = cfg["R"] * rho * 600.0 * (cfg["T0"] - cfg["bath"]) / cfg["t_end"]
    return ((res / scale) ** 2).mean()


def ic_loss(model, r_ic, cfg):
    """Начальное условие T(r,0) = T0."""
    T = predict_T(model, r_ic, torch.zeros_like(r_ic), cfg)
    return (((T - cfg["T0"]) / (cfg["T0"] - cfg["bath"])) ** 2).mean()


def bc_loss(model, t_bc, data, prop, cfg, h_fn=None, bc_scale=None):
    """ГУ 3-го рода на r=R: λ·T_r + h(T_s)·(T_s − T_bath) = 0.

    ``h_fn`` — callable T_s -> h (по умолчанию кривая из ``data["htc"]``); для
    обратной задачи сюда подставляется обучаемая кривая. ``bc_scale`` — нормировка
    невязки (по умолчанию по номинальному пику h).
    """
    r = torch.full_like(t_bc, cfg["R"]).requires_grad_(True)
    T = predict_T(model, r, t_bc, cfg)
    T_r = _grad(T, r)
    lam, _ = pde_linear(T, prop["lam_x"], prop["lam_y"])
    if h_fn is None:
        h_fn = lambda Ts: _htc_torch(Ts, cfg["bath"], data["htc"]) * data.get("htc_scale", 1.0)
    h = h_fn(T)
    res = lam * T_r + h * (T - cfg["bath"])
    scale = bc_scale if bc_scale is not None else data["htc"].nucleate.h_peak * (cfg["T0"] - cfg["bath"])
    return ((res / scale) ** 2).mean()


def data_loss(model, r_data, t_data, T_data, cfg):
    """Данные датчиков (в К)."""
    T = predict_T(model, r_data, t_data, cfg)
    return (((T - T_data) / (cfg["T0"] - cfg["bath"])) ** 2).mean()


class LossBundle:
    """Взвешенная сумма лоссов с адаптивной балансировкой по нормам градиентов.

    Веса ``w_k ∝ base_k / ||∇θ L_k||`` (GradNorm-lite): выравнивают вклад каждого
    слагаемого в суммарный градиент, поэтому ни один член (например PDE, который
    быстро уходит в ~0) не «схлопывает» обучение. Пересчёт — раз в ``balance_every``
    эпох; между пересчётами веса фиксированы. При ``adaptive=False`` — статичные
    ``base_weights``.
    """

    def __init__(self, base_weights: dict, adaptive: bool = True) -> None:
        self.base = dict(base_weights)
        self.weights = dict(base_weights)
        self.adaptive = adaptive

    def total(self, losses: dict):
        """Взвешенная сумма и текущие веса."""
        return sum(self.weights[k] * losses[k] for k in losses), dict(self.weights)

    def balance(self, model_or_params, losses: dict) -> None:
        """Обновить веса по нормам градиентов (GradNorm-lite).

        ``model_or_params`` — nn.Module или список тензоров (для совместной
        балансировки прямой сети и обучаемых параметров HTC).
        """
        if not self.adaptive:
            return
        params = (list(model_or_params.parameters()) if hasattr(model_or_params, "parameters")
                  else list(model_or_params))
        params = [p for p in params if p.requires_grad]
        norms = {}
        for k, loss in losses.items():
            g = torch.autograd.grad(loss, params, retain_graph=True, allow_unused=True)
            s = sum((gi**2).sum() for gi in g if gi is not None)
            norms[k] = float(torch.sqrt(s).detach()) + 1e-12
        w = {k: self.base[k] / norms[k] for k in norms}
        s_w, s_b = sum(w.values()), sum(self.base.values())
        self.weights = {k: v * s_b / (s_w + 1e-12) for k, v in w.items()}
