"""Тесты M5: обратная задача — TrainableHTC, структура run_inverse, приёмка на нефти."""

from __future__ import annotations

import copy
import os

import numpy as np
import pytest
import torch

from qpinn.physics.config import load_htc, load_yaml
from qpinn.physics.htc import heat_transfer_coefficient
from qpinn.pinn.inverse import (
    ALL_KEYS,
    TrainableHTC,
    recover_params,
    run_inverse,
    true_params,
)

DATA = "data/processed"


def _has_data() -> bool:
    return os.path.exists(DATA + "/runs.parquet")


def test_trainable_htc_matches_numpy() -> None:
    """При theta=0 TrainableHTC == numpy-кривая кипения (корректность torch-реализации)."""
    p = load_htc()["water"]
    mod = TrainableHTC(p).double()
    Tb = 293.15
    T_s = torch.tensor([50.0, 200.0, 350.0, 600.0, 850.0], dtype=torch.float64) + Tb
    h_torch = mod(T_s, Tb).detach().numpy()
    h_np = np.asarray(heat_transfer_coefficient(T_s.numpy(), Tb, p), dtype=float)
    assert np.allclose(h_torch, h_np, rtol=1e-6, atol=1e-3)


def test_true_params_scaling() -> None:
    """true_params: h-уровни × htc_scale, позиции ΔT — без масштаба."""
    base = true_params("water", 1.0)
    scaled = true_params("water", 1.2)
    assert scaled["nucleate.h_peak"] == pytest.approx(base["nucleate.h_peak"] * 1.2)
    assert scaled["film.h"] == pytest.approx(base["film.h"] * 1.2)
    assert scaled["nucleate.dT_peak"] == pytest.approx(base["nucleate.dT_peak"])


def test_recover_params_init_is_nominal() -> None:
    """Восстановленные параметры при инициализации (theta=0) равны номиналу."""
    mod = TrainableHTC(load_htc()["oil_i20"]).double()
    rec = recover_params(mod)
    tru = true_params("oil_i20", 1.0)
    assert set(rec) >= set(ALL_KEYS)
    for k in ALL_KEYS:
        assert rec[k] == pytest.approx(tru[k], rel=1e-9)


def test_run_inverse_smoke() -> None:
    """Структура результата инверсии (быстро, 60 эпох)."""
    if not _has_data():
        pytest.skip("нет data/processed")
    cfg = copy.deepcopy(load_yaml("configs/inverse.yaml"))
    cfg["training"].update(epochs=60, lbfgs_iters=0)
    out = run_inverse("oil_20_run00", data_dir=DATA, config=cfg)
    assert set(out["recovered"]) >= set(ALL_KEYS)
    assert np.isfinite(out["holdout_mae_C"]) and out["holdout_mae_C"] > 0
    assert all(v > 0 for v in out["recovered"].values())


def test_inverse_oil_acceptance() -> None:
    """Нефть, номинал: параметры в ±30%, holdout ≤5 °C (600 эпох)."""
    if not _has_data():
        pytest.skip("нет data/processed")
    cfg = copy.deepcopy(load_yaml("configs/inverse.yaml"))
    cfg["training"].update(epochs=600, lbfgs_iters=80)
    out = run_inverse("oil_20_run00", data_dir=DATA, config=cfg)
    for k in ALL_KEYS:
        rel = abs(out["recovered"][k] - out["true"][k]) / out["true"][k]
        assert rel <= 0.30, f"{k}: отн. ошибка {rel:.2f} > 0.30"
    assert out["holdout_mae_C"] <= 5.0, f"holdout {out['holdout_mae_C']:.2f} > 5"
