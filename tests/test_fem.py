"""Тесты эталонного FEM-решателя: аналитика, энергобаланс, сходимость."""

from __future__ import annotations

import time

import numpy as np

from qpinn.physics.config import Curve, MaterialProperties
from qpinn.solver.analytical import cylinder_1d_analytic
from qpinn.solver.fem_solver import FEMSolver

_R, _T0, _TB, _H, _K, _RHO, _CP = 5e-3, 1173.15, 293.15, 2000.0, 40.0, 7850.0, 600.0


def _constant_material() -> MaterialProperties:
    """Материал с постоянными λ, c_p и нулевой фазой (для аналитики)."""
    return MaterialProperties(
        grade="test", density=_RHO,
        lambda_curve=Curve(np.array([200.0, 1500.0]), np.array([_K, _K])),
        cp_curve=Curve(np.array([200.0, 1500.0]), np.array([_CP, _CP])),
        ms=593.15, b_km=0.011, latent_pearlite=0.0, latent_martensite=0.0,
        ttt={"Ae1": 1000.0, "T_nose": 850.0, "tau_s_min": 1e9, "tau_f_min": 1e9,
             "width_s": 100.0, "width_f": 100.0, "n": 1.5},
    )


def _uniform_solver(nr: int, **kw) -> FEMSolver:
    """1D-радиальная задача: постоянное h на боковой, торцы адиабатичны."""
    return FEMSolver(R=_R, L=2e-3, nr=nr, nz=3, T0=_T0, T_bath=_TB,
                     material=_constant_material(), htc=lambda z, Ts, Tb: _H,
                     adiabatic_ends=True, with_phase=False, **kw)


def test_analytic_1d_cylinder() -> None:
    """Профиль T(r) совпадает с рядом Бесселя (ошибка < 0.5%)."""
    s = _uniform_solver(nr=40, dT_target=2.0, picard_tol=0.01)
    res = s.solve(t_end=10.0, field_hz=5.0)
    tt = res.times[-1]
    Tana = cylinder_1d_analytic(res.nodes[0], tt, _R, _T0, _TB, _H, _K, _RHO, _CP)
    err = np.max(np.abs(res.T[-1] - Tana)) / (_T0 - _TB)
    assert err < 5e-3


def test_energy_balance_with_phase() -> None:
    """Баланс энергии с фазовым переходом: расхождение ≤ 1%."""
    s = FEMSolver(nr=8, nz=20, dT_target=10.0, picard_tol=0.05)
    E0 = s.conserved_energy()
    res = s.solve(t_end=3.0, field_hz=10.0)
    Eend = s.conserved_energy()
    bal = abs(res.energy_out - (E0 - Eend)) / abs(E0 - Eend)
    assert bal < 1e-2


def test_mesh_convergence() -> None:
    """Ошибка относительно аналитики убывает при измельчении сетки."""
    errs = []
    for nr in (10, 24, 40):
        s = _uniform_solver(nr=nr, dT_target=1.0, dt_max=0.1, picard_tol=0.005)
        res = s.solve(t_end=1.0, field_hz=20.0)
        Tana = cylinder_1d_analytic(res.nodes[0], 1.0, _R, _T0, _TB, _H, _K, _RHO, _CP)
        errs.append(np.max(np.abs(res.T[-1] - Tana)) / (_T0 - _TB))
    assert errs[0] > errs[1] > errs[2]


def test_result_shapes_and_phase_sum() -> None:
    """Формы результата, Σf = 1, экспорт 10 Гц датчиков."""
    s = FEMSolver(nr=8, nz=20, dT_target=10.0, picard_tol=0.05)
    res = s.solve(t_end=2.0, field_hz=1.0, sensor_hz=10.0)
    assert res.T.shape[0] == len(res.times)
    assert res.sensor_T.shape == (2, len(res.sensor_times))
    assert abs(len(res.sensor_times) - 21) <= 1
    total = res.pearlite[-1] + res.martensite[-1] + res.austenite[-1]
    assert np.allclose(total, 1.0, atol=1e-9)


def test_run_60s_under_one_minute() -> None:
    """Один production-прогон 60 с выполняется < 1 мин."""
    s = FEMSolver()
    t0 = time.time()
    s.solve(t_end=60.0, field_hz=1.0, sensor_hz=10.0)
    assert time.time() - t0 < 60.0


def test_water_quench_martensite() -> None:
    """Водяная закалка стали 45 -> преимущественно мартенсит, а не перлит."""
    solver = FEMSolver(nr=8, nz=20)
    res = solver.solve(t_end=90.0, field_hz=20.0)
    assert float(res.martensite[-1].mean()) > 0.5
    assert float(res.pearlite[-1].mean()) < 0.2
