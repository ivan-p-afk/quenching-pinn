"""Тесты M6: 2D-осесимметричная PINN — форма, 2D-данные, лоссы, сходимость."""

from __future__ import annotations

import copy
import os

import numpy as np
import pytest
import torch

from qpinn.physics.config import load_yaml
from qpinn.pinn import losses2d as L2
from qpinn.pinn.data2d import load_training_data_2d
from qpinn.pinn.model import PINN
from qpinn.pinn.train import _prop_tensors
from qpinn.pinn.train2d import field_l2, load_model_2d, predict_numpy_2d, train_2d

DATA = "data/processed"


def _has_2d() -> bool:
    if not os.path.exists(DATA + "/runs.parquet"):
        return False
    from qpinn.registry.catalog import get_run
    return get_run("zonal_water_40_run00", DATA) is not None


def test_model_3d_input_shape() -> None:
    """Сеть с in_features=3: (r,z,t) -> (N,)."""
    m = PINN(16, 3, 3).double()
    coords = [torch.rand(7, dtype=torch.float64) for _ in range(3)]
    assert m(*coords).shape == (7,)


def test_load_2d_grid() -> None:
    """2D-загрузчик: регулярная сетка 13×61, L=0.1, датчик z=0.05."""
    if not _has_2d():
        pytest.skip("нет 2D данных")
    d = load_training_data_2d("zonal_water_40", DATA)
    assert d["L"] == pytest.approx(0.1, abs=1e-6)
    assert d["r_grid"].size == 13 and d["z_grid"].size == 61
    assert d["sensor_z"][0] == pytest.approx(0.05, abs=1e-9)
    assert len(d["zones"]) == 2


def test_2d_losses_finite() -> None:
    """Все 2D-лоссы конечны на случайной сети."""
    if not _has_2d():
        pytest.skip("нет 2D данных")
    d = load_training_data_2d("zonal_water_40", DATA)
    cfg = {"R": d["R"], "L": d["L"], "t_end": d["t_end"], "T0": d["T0"], "bath": d["bath"]}
    prop = _prop_tensors(d["material"], "cpu")
    m = PINN(16, 3, 3).double()
    n = 20
    rand = lambda: torch.rand(n, dtype=torch.float64)
    q = torch.zeros(n, dtype=torch.float64)
    assert torch.isfinite(L2.pde_loss_2d(m, rand() * d["R"], rand() * d["L"], rand() * d["t_end"], q, prop, cfg))
    assert torch.isfinite(L2.ic_loss_2d(m, rand() * d["R"], rand() * d["L"], cfg))
    assert torch.isfinite(L2.bc_lateral_loss(m, rand() * d["L"], rand() * d["t_end"], d["zones"], prop, cfg))
    assert torch.isfinite(L2.bc_ends_loss(m, rand() * d["R"], rand() * d["t_end"], 0.0, cfg))


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    if not _has_2d():
        pytest.skip("нет 2D данных")
    cfg = copy.deepcopy(load_yaml("configs/pinn_2d.yaml"))
    cfg["sampling"].update(pde=300, ic=64, bc_lateral=32, bc_ends=32, field_snapshots=100, resample_every=50)
    cfg["training"].update(epochs=250, lbfgs_iters=0, checkpoint_every=1000, lr=1e-3, lr_final=1e-4)
    ck = tmp_path_factory.mktemp("p2d")
    return train_2d("zonal_water_40", epochs=250, data_dir=DATA, config=cfg, device="cpu", checkpoint_dir=str(ck))


def test_model_fits_ic(trained) -> None:
    """После обучения модель усваивает НУ: T(r,z,0) ≈ T0 (детерминированно)."""
    m, c, hist, _i = trained
    assert np.isfinite(hist["total"][-1])
    rng = np.random.default_rng(0)
    r = rng.uniform(0.0, 0.005, 200)
    z = rng.uniform(0.0, 0.1, 200)
    T = predict_numpy_2d(m, r, z, np.zeros(200), c, "cpu")
    ic_err = float(np.mean(np.abs(T - c["T0"])) / (c["T0"] - c["bath"]))
    assert ic_err < 0.35, f"IC-ошибка {ic_err:.2f} > 0.35"


def test_predict_and_l2(trained) -> None:
    """Предсказание поля и конечная L2-ошибка."""
    m, c, _h, _i = trained
    d = load_training_data_2d("zonal_water_40", DATA)
    l2 = field_l2(m, c, d, "cpu", n=2000)
    assert np.isfinite(l2) and l2 > 0
    T = predict_numpy_2d(m, np.array([0.0, 0.002]), np.array([0.05, 0.05]), np.array([0.0, 0.0]), c, "cpu")
    assert T.shape == (2,) and np.all(np.isfinite(T))


def test_load_model_2d_roundtrip(tmp_path) -> None:
    """Сохранение/загрузка 2D-чекпоинта: предсказания совпадают."""
    cfg = {"R": 5e-3, "L": 0.1, "t_end": 60.0, "T0": 1173.15, "bath": 293.15}
    config = {"network": {"hidden": 16, "layers": 3, "in_features": 3}}
    m = PINN(16, 3, 3).double()
    torch.save({"model": m.state_dict(), "cfg": cfg, "config": config, "epoch": 0},
               tmp_path / "pinn2d_zonal_water_40.pt")
    m2, cfg2 = load_model_2d("zonal_water_40", str(tmp_path), "cpu")
    r = np.array([0.0, 2e-3])
    z = np.array([0.02, 0.08])
    t = np.array([1.0, 5.0])
    assert np.allclose(predict_numpy_2d(m, r, z, t, cfg, "cpu"),
                       predict_numpy_2d(m2, r, z, t, cfg2, "cpu"))
