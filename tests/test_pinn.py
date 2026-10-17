"""Тесты M4: PINN — прямая форма/нормировка, лоссы, балансировка, сходимость, оценка."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from qpinn.physics.config import load_yaml
from qpinn.pinn.data import load_training_data
from qpinn.pinn.evaluate import evaluate_scenario, predict_numpy
from qpinn.pinn.losses import (
    LossBundle,
    bc_loss,
    data_loss,
    ic_loss,
    pde_loss,
    predict_T,
)
from qpinn.pinn.model import PINN
from qpinn.pinn.train import load_model, train

DATA = "data/sample"


def _small_cfg() -> dict:
    """Облегчённый конфиг для быстрого обучения в тестах."""
    cfg = copy.deepcopy(load_yaml("configs/pinn.yaml"))
    cfg["sampling"].update(pde=200, ic=32, bc=32, resample_every=50)
    cfg["training"].update(epochs=60, lbfgs_iters=0, checkpoint_every=1000, lr=5e-3, lr_final=5e-4)
    return cfg


def _prop(material) -> dict:
    t = lambda a: torch.tensor(np.asarray(a, dtype=float), dtype=torch.float64)
    return {"lam_x": t(material.lambda_curve.x), "lam_y": t(material.lambda_curve.y),
            "cp_x": t(material.cp_curve.x), "cp_y": t(material.cp_curve.y),
            "rho": float(material.density)}


def _cfg_from(d: dict) -> dict:
    return {"R": d["R"], "t_end": d["t_end"], "T0": d["T0"], "bath": d["bath"]}


# --- модель и нормировка ---------------------------------------------------

def test_model_forward_shape() -> None:
    """Прямой проход сети: (N,) -> (N,)."""
    m = PINN(hidden=16, layers=3).double()
    r = torch.rand(7, dtype=torch.float64)
    t = torch.rand(7, dtype=torch.float64)
    assert m(r, t).shape == (7,)


def test_predict_T_constant_bath() -> None:
    """Нулевая сеть -> T = T_bath (проверка денормировки)."""
    m = PINN(hidden=8, layers=2).double()
    for p in m.parameters():
        torch.nn.init.zeros_(p)
    cfg = {"R": 5e-3, "t_end": 60.0, "T0": 1173.15, "bath": 293.15}
    r = torch.tensor([0.0, 2.5e-3, 5e-3], dtype=torch.float64)
    t = torch.zeros(3, dtype=torch.float64)
    T = predict_T(m, r, t, cfg)
    assert torch.allclose(T, torch.full_like(T, cfg["bath"]))


# --- данные и лоссы --------------------------------------------------------

def test_load_training_data() -> None:
    """Загрузка run00: радиус, датчики, границы температур."""
    d = load_training_data("oil_20", DATA)
    assert d["R"] == pytest.approx(5e-3, abs=1e-6)
    assert d["sensor_r"].tolist() == [0.0, 0.004]
    assert d["sensor_T"].shape[0] == 2
    assert d["T0"] > d["bath"]


def test_losses_finite() -> None:
    """Все лоссы конечны на случайной сети."""
    d = load_training_data("oil_20", DATA)
    cfg, prop = _cfg_from(d), _prop(d["material"])
    m = PINN(hidden=16, layers=3).double()
    n = 32
    q = torch.zeros(n, dtype=torch.float64)
    r = torch.rand(n, dtype=torch.float64) * d["R"]
    t = torch.rand(n, dtype=torch.float64) * d["t_end"]
    assert torch.isfinite(pde_loss(m, r, t, q, prop, cfg))
    assert torch.isfinite(ic_loss(m, r, cfg))
    assert torch.isfinite(bc_loss(m, t, d, prop, cfg))
    assert torch.isfinite(data_loss(m, r, t, torch.full((n,), d["T0"], dtype=torch.float64), cfg))


def test_balance_updates_weights() -> None:
    """Адаптивная балансировка меняет веса и сохраняет их положительность."""
    d = load_training_data("oil_20", DATA)
    cfg, prop = _cfg_from(d), _prop(d["material"])
    m = PINN(hidden=16, layers=3).double()
    n = 32
    q = torch.zeros(n, dtype=torch.float64)
    r = torch.rand(n, dtype=torch.float64) * d["R"]
    t = torch.rand(n, dtype=torch.float64) * d["t_end"]
    losses = {
        "pde": pde_loss(m, r, t, q, prop, cfg),
        "ic": ic_loss(m, r, cfg),
        "bc": bc_loss(m, t, d, prop, cfg),
        "data": data_loss(m, r, t, torch.full((n,), d["T0"], dtype=torch.float64), cfg),
    }
    b = LossBundle({"pde": 1.0, "ic": 10.0, "bc": 10.0, "data": 100.0}, adaptive=True)
    assert b.weights == b.base
    b.balance(m, losses)
    assert b.weights != b.base
    assert all(v > 0 for v in b.weights.values())


# --- обучение и оценка (однo обучение на модуль) ---------------------------

@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    ck = tmp_path_factory.mktemp("pinn")
    cfg = _small_cfg()
    model, scfg, hist, info = train("oil_20", epochs=cfg["training"]["epochs"], data_dir=DATA,
                                    config=cfg, device="cpu", checkpoint_dir=str(ck))
    return model, scfg, hist, info


def test_training_decreases_loss(trained) -> None:
    """За ≤100 эпох суммарный лосс убывает."""
    _m, _c, hist, _i = trained
    assert torch.isfinite(torch.tensor(hist["total"][-1]))
    assert hist["total"][-1] < hist["total"][0]


def test_predict_numpy_shape(trained) -> None:
    """Инференс: numpy -> numpy нужной формы."""
    m, scfg, _h, _i = trained
    r = np.linspace(0.0, scfg["R"], 20)
    t = np.linspace(0.0, scfg["t_end"], 20)
    T = predict_numpy(m, r, t, scfg, "cpu")
    assert T.shape == (20,)
    assert np.all(np.isfinite(T))


def test_evaluate_smoke(trained) -> None:
    """Оценка MAE на датчиках (таблица робастности) на образце данных."""
    m, scfg, _h, _i = trained
    df, summ = evaluate_scenario(m, scfg, "oil_20", data_dir=DATA, device="cpu")
    assert summ["n"] >= 1
    assert np.isfinite(summ["mean_C"])
    assert (df["MAE_C"] >= 0).all()


def test_model_2d_forward() -> None:
    """Задел под 2D: сеть с in_features=3 принимает (r, z, t)."""
    m = PINN(hidden=8, layers=2, in_features=3).double()
    coords = [torch.rand(5, dtype=torch.float64) for _ in range(3)]
    assert m(*coords).shape == (5,)


def test_load_model_roundtrip(trained) -> None:
    """Сохранение/загрузка чекпоинта: предсказания совпадают (in_features сохраняется)."""
    m, scfg, _h, info = trained
    ck_dir = str(Path(info["checkpoint"]).parent)
    m2, cfg2 = load_model("oil_20", ck_dir, "cpu")
    r = np.linspace(0.0, scfg["R"], 10)
    t = np.linspace(0.0, scfg["t_end"], 10)
    assert np.allclose(predict_numpy(m, r, t, scfg, "cpu"), predict_numpy(m2, r, t, cfg2, "cpu"))


def test_zonal_and_dim2_guard() -> None:
    """Зональные при dim=1 -> ValueError; dim=2 (M5) -> NotImplementedError."""
    import os

    from qpinn.registry.catalog import get_run

    if not os.path.exists("data/processed/runs.parquet"):
        pytest.skip("нет data/processed")
    if get_run("zonal_water_40_run00", "data/processed") is None:
        pytest.skip("нет зонального прогона")
    with pytest.raises(ValueError):
        load_training_data("zonal_water_40", "data/processed", dim=1)
    with pytest.raises(NotImplementedError):
        load_training_data("oil_20", "data/processed", dim=2)
