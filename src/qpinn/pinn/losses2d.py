"""Лоссы 2D-осесимметричной PINN (r,z,t) для зональных сценариев h(z)."""

from __future__ import annotations

import torch

from .losses import _grad, _htc_torch, pde_linear


def predict_T_2d(model, r, z, t, cfg):
    """Физическая T(r,z,t) = bath + net(r/R, z/L, t/t_end)·(T0−bath)."""
    return cfg["bath"] + model(r / cfg["R"], z / cfg["L"], t / cfg["t_end"]) * (cfg["T0"] - cfg["bath"])


def _htc_zones(z, T_s, T_bath, zones):
    """h(z, T_s): выбор зоны по z (последняя подходящая зона выигрывает)."""
    h = _htc_torch(T_s, T_bath, zones[0].params)
    for zn in zones[1:]:
        h = torch.where(z >= zn.z_min, _htc_torch(T_s, T_bath, zn.params), h)
    return h


def pde_loss_2d(model, r, z, t, q_vals, prop, cfg):
    """Невязка r·ρc_p·T_t − λ(r·T_rr+T_r) − r·λ·T_zz − r·λ'(T_r²+T_z²) − r·q = 0."""
    r = r.clone().requires_grad_(True)
    z = z.clone().requires_grad_(True)
    t = t.clone().requires_grad_(True)
    T = predict_T_2d(model, r, z, t, cfg)
    T_t, T_r = _grad(T, t), _grad(T, r)
    T_rr = _grad(T_r, r)
    T_z = _grad(T, z)
    T_zz = _grad(T_z, z)
    lam, dlam = pde_linear(T, prop["lam_x"], prop["lam_y"])
    cp, _ = pde_linear(T, prop["cp_x"], prop["cp_y"])
    rho = prop["rho"]
    res = (r * rho * cp * T_t - lam * (r * T_rr + T_r) - r * lam * T_zz
           - r * dlam * (T_r ** 2 + T_z ** 2) - r * q_vals)
    scale = cfg["R"] * rho * 600.0 * (cfg["T0"] - cfg["bath"]) / cfg["t_end"]
    return ((res / scale) ** 2).mean()


def ic_loss_2d(model, r, z, cfg):
    """Начальное условие T(r,z,0)=T0."""
    T = predict_T_2d(model, r, z, torch.zeros_like(r), cfg)
    return (((T - cfg["T0"]) / (cfg["T0"] - cfg["bath"])) ** 2).mean()


def bc_lateral_loss(model, z_bc, t_bc, zones, prop, cfg):
    """ГУ 3-го рода на r=R: λ·T_r + h(z,T_s)·(T_s−T_bath) = 0."""
    r = torch.full_like(z_bc, cfg["R"]).requires_grad_(True)
    T = predict_T_2d(model, r, z_bc, t_bc, cfg)
    T_r = _grad(T, r)
    lam, _ = pde_linear(T, prop["lam_x"], prop["lam_y"])
    h = _htc_zones(z_bc, T, cfg["bath"], zones)
    res = lam * T_r + h * (T - cfg["bath"])
    h_ref = max(zn.params.nucleate.h_peak for zn in zones)
    return ((res / (h_ref * (cfg["T0"] - cfg["bath"]))) ** 2).mean()


def bc_ends_loss(model, r_ends, t_ends, z_val, cfg):
    """Адиабатические торцы z∈{0,L}: ∂T/∂z = 0."""
    z = torch.full_like(r_ends, z_val).requires_grad_(True)
    T = predict_T_2d(model, r_ends, z, t_ends, cfg)
    T_z = _grad(T, z)
    scale = (cfg["T0"] - cfg["bath"]) / cfg["L"]
    return ((T_z / scale) ** 2).mean()


def data_loss_2d(model, r, z, t, T_data, cfg):
    """Данные: датчики + редкие снимки поля (в К)."""
    T = predict_T_2d(model, r, z, t, cfg)
    return (((T - T_data) / (cfg["T0"] - cfg["bath"])) ** 2).mean()
