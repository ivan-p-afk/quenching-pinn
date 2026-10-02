"""Эталонный FEM-решатель (осесимметричная теплопроводность + фазовые переходы).

2D осесимметричная (r,z) задача теплопроводности для прутка стали 45:
    ρ c_p(T) ∂T/∂t = (1/r)∂(r λ(T) ∂T/∂r)/∂r + ∂(λ(T) ∂T/∂z)/∂z + q_фаз,
    q_фаз = ρ Σ L_k ∂f_k/∂t,
с симметрией на оси r=0 и ГУ 3-го рода (единая кривая кипения h(T)) на всей
смоченной поверхности r=R; торцы по умолчанию теплоизолированы (приближение длинного прутка / бесконечного цилиндра; учёт торцов и фронта смачивания — M6).
Численно: неявный Эйлер + итерации Пикара, адаптивный dt; сборка через scikit-fem
(Basis/FacetBasis), разреженный решатель scipy. Фазовые доли — узловые поля,
интегрируются локально по кинетике (physics/kinetics). Энергии — на радиан
(множитель 2π сокращается), т.е. в Дж/рад.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import scipy.sparse.linalg as spla
from scipy.integrate import cumulative_trapezoid
from skfem import Basis, BilinearForm, ElementTriP1, FacetBasis, LinearForm, MeshTri, asm
from skfem.helpers import dot, grad

from ..physics import kinetics, properties
from ..physics.config import MaterialProperties, load_material

HTCFunc = Callable[..., np.ndarray]


@dataclass
class Result:
    """Результат расчёта: поля (field_hz) и датчики (sensor_hz)."""

    times: np.ndarray
    T: np.ndarray
    pearlite: np.ndarray
    martensite: np.ndarray
    austenite: np.ndarray
    nodes: np.ndarray
    triangles: np.ndarray
    sensor_times: np.ndarray
    sensor_T: np.ndarray
    sensor_coords: np.ndarray
    energy_out: float


class FEMSolver:
    """Осесимметричный FEM-решатель теплопроводности с фазовыми переходами."""

    def __init__(self, R: float = 5e-3, L: float = 100e-3, nr: int = 10, nz: int = 80,
                 T0: float = 1173.15, T_bath: float = 293.15,
                 material: MaterialProperties | None = None, htc: HTCFunc | None = None,
                 medium: str = "water",
                 adiabatic_ends: bool = True, with_phase: bool = True,
                 dt0: float = 0.05, dt_min: float = 1e-3, dt_max: float = 2.0,
                 dT_target: float = 20.0, picard_tol: float = 0.05, picard_max: int = 4,
                 initial_T=None, initial_f_p=None, initial_f_m=None, initial_S=None) -> None:
        self.R, self.L, self.T_bath = R, L, T_bath
        self.material = material or load_material()
        self.medium = medium
        self.adiabatic_ends, self.with_phase = adiabatic_ends, with_phase
        self._htc = htc if htc is not None else self._default_htc()
        self.mesh = MeshTri.init_tensor(np.linspace(0.0, R, nr + 1), np.linspace(0.0, L, nz + 1))
        self.basis = Basis(self.mesh, ElementTriP1())
        self.N = self.basis.N
        self.facet_basis = FacetBasis(self.mesh, ElementTriP1(), facets=self._boundary_facets())
        self.T = np.full(self.N, T0) if initial_T is None else np.array(initial_T, dtype=float)
        self.f_p = np.zeros(self.N) if initial_f_p is None else np.array(initial_f_p, dtype=float)
        self.f_m = np.zeros(self.N) if initial_f_m is None else np.array(initial_f_m, dtype=float)
        self.S = np.zeros(self.N) if initial_S is None else np.array(initial_S, dtype=float)
        self.dt0, self.dt_min, self.dt_max = dt0, dt_min, dt_max
        self.dT_target, self.picard_tol, self.picard_max = dT_target, picard_tol, picard_max

        @BilinearForm
        def _unit(u, v, w):
            return u * v * w.x[0]
        self._Mr = asm(_unit, self.basis)
        self._Tg = np.linspace(T_bath - 100.0, T0 + 100.0, 4000)
        self._Cg = cumulative_trapezoid(properties.specific_heat_capacity(self._Tg, self.material), self._Tg, initial=0.0)

    def _default_htc(self) -> HTCFunc:
        """Единая кривая кипения h(T_пов) выбранной среды на всей поверхности.

        Весь цилиндр погружён в среду: h зависит только от локальной
        температуры поверхности (режимы плёнка→переход→пузырьковое→конвекция),
        без разбиения по z. Охлаждение радиальное (сбоку к центру).
        """
        from ..physics.config import load_htc
        from ..physics.htc import heat_transfer_coefficient
        params = load_htc()[self.medium]
        return lambda z, Ts, Tb: heat_transfer_coefficient(Ts, Tb, params)

    def _boundary_facets(self) -> np.ndarray:
        boundary = self.mesh.boundary_facets()
        fc = self.mesh.facets[:, boundary]
        mid_r = self.mesh.p[0, fc].mean(axis=0)
        bc = boundary[mid_r > 1e-9]
        if self.adiabatic_ends:
            mid_z = self.mesh.p[1, self.mesh.facets[:, bc]].mean(axis=0)
            bc = bc[(mid_z > 1e-9) & (mid_z < self.L - 1e-9)]
        return bc

    def _assemble(self, T_iter, f_p_new, f_m_new, dt):
        mat, rho = self.material, self.material.density
        Tq = self.basis.interpolate(T_iter).value
        Tn_q = self.basis.interpolate(self.T).value
        lam = properties.thermal_conductivity(Tq, mat)
        cp = properties.specific_heat_capacity(Tq, mat)

        @BilinearForm
        def mass(u, v, w):
            return rho * cp * (1.0 / dt) * u * v * w.x[0]

        @BilinearForm
        def stiff(u, v, w):
            return lam * dot(grad(u), grad(v)) * w.x[0]

        @LinearForm
        def mass_old(v, w):
            return rho * cp * Tn_q * (1.0 / dt) * v * w.x[0]

        A = asm(mass, self.basis) + asm(stiff, self.basis)
        b = asm(mass_old, self.basis)

        fb, Tf, htc, Tb = self.facet_basis, self.facet_basis.interpolate(T_iter).value, self._htc, self.T_bath

        @BilinearForm
        def robin(u, v, w):
            return htc(w.x[1], Tf, Tb) * u * v * w.x[0]

        @LinearForm
        def robin_load(v, w):
            return htc(w.x[1], Tf, Tb) * Tb * v * w.x[0]

        A = A + asm(robin, fb)
        b = b + asm(robin_load, fb)

        if self.with_phase:
            q = rho * (mat.latent_pearlite * (f_p_new - self.f_p) / dt
                       + mat.latent_martensite * (f_m_new - self.f_m) / dt)
            qq = self.basis.interpolate(q).value

            @LinearForm
            def source(v, w):
                return qq * v * w.x[0]

            b = b + asm(source, self.basis)
        return A.tocsc(), b

    def _solve_step(self, dt):
        T_iter = self.T.copy()
        f_p_new, f_m_new, S_new = self.f_p, self.f_m, self.S
        for _ in range(self.picard_max):
            if self.with_phase:
                f_p_new, f_m_new, S_new = kinetics.phase_state_advance(
                    self.f_p, self.f_m, self.S, T_iter, dt, self.material)
            A, b = self._assemble(T_iter, f_p_new, f_m_new, dt)
            T_new = spla.spsolve(A, b)
            if float(np.max(np.abs(T_new - T_iter))) < self.picard_tol:
                return T_new, f_p_new, f_m_new, S_new, True
            T_iter = T_new
        return T_iter, f_p_new, f_m_new, S_new, False

    def _boundary_heat(self, T) -> float:
        fb, Tf, htc, Tb = self.facet_basis, self.facet_basis.interpolate(T).value, self._htc, self.T_bath

        @LinearForm
        def flux(v, w):
            return htc(w.x[1], Tf, Tb) * (Tf - Tb) * v * w.x[0]
        return float(asm(flux, fb).sum())

    def _integrate(self, phi) -> float:
        return float((self._Mr @ phi).sum())

    def conserved_energy(self) -> float:
        """Консервативная энергия (на радиан): ρ(C(T) − Σ L_k f_k), Дж/рад.

        Убывает только за счёт теплоотдачи с поверхности (интегральная форма
        баланса энергии с латентным теплом): dE/dt = −∮ h(T−T_bath) ds.
        """
        C = np.interp(self.T, self._Tg, self._Cg)
        rho, mat = self.material.density, self.material
        return rho * (self._integrate(C) - mat.latent_pearlite * self._integrate(self.f_p)
                      - mat.latent_martensite * self._integrate(self.f_m))

    def solve(self, t_end: float, field_hz: float = 1.0,
              sensor_points=None, sensor_hz: float = 10.0) -> Result:
        """Временной цикл: поля на частоте field_hz, датчики — sensor_hz.

        Датчики интерполируются на равномерную сетку sensor_hz (истинная частота
        дискретизации); поля — снимки на шагах, ближайших к меткам field_hz.
        """
        if sensor_points is None:
            sensor_points = np.array([[0.0, self.L / 2], [self.R, self.L / 2]])
        sensor_points = np.asarray(sensor_points, dtype=float)
        n_sensors = sensor_points.shape[0]
        try:
            P = self.basis.probes(sensor_points.T)
            probe = lambda TT: np.asarray(P @ TT)
        except Exception:
            nodes = self.mesh.p
            idx = [int(np.argmin((nodes[0] - r) ** 2 + (nodes[1] - z) ** 2)) for r, z in sensor_points]
            probe = lambda TT: np.asarray(TT[idx])
        times, Tfields, fPs, fMs = [], [], [], []
        step_ts, step_sensors = [0.0], [probe(self.T)]
        next_field = 0.0
        self._energy_out = 0.0

        def record_field(tt):
            nonlocal next_field
            if tt >= next_field - 1e-12:
                times.append(tt)
                Tfields.append(self.T.copy())
                fPs.append(self.f_p.copy())
                fMs.append(self.f_m.copy())
                next_field += 1.0 / field_hz

        t, dt = 0.0, self.dt0
        dt_cap = 1.0 / field_hz
        record_field(0.0)
        while t < t_end - 1e-12:
            dt = min(dt, t_end - t, dt_cap)
            T_old = self.T
            T_new, f_p_new, f_m_new, S_new, _ok = self._solve_step(dt)
            self._energy_out += 0.5 * (self._boundary_heat(T_old) + self._boundary_heat(T_new)) * dt
            self.T, self.f_p, self.f_m, self.S = T_new, f_p_new, f_m_new, S_new
            t += dt
            record_field(t)
            step_ts.append(t)
            step_sensors.append(probe(self.T))
            dmax = float(np.max(np.abs(T_new - T_old)))
            dt = float(np.clip(dt * self.dT_target / max(dmax, 1e-6), 0.5 * dt, 2.0 * dt))
            dt = float(np.clip(dt, self.dt_min, min(self.dt_max, dt_cap)))
        step_ts = np.asarray(step_ts)
        step_sensors = np.asarray(step_sensors).reshape(len(step_ts), n_sensors)
        tgrid = np.arange(0.0, t_end + 1e-9, 1.0 / sensor_hz)
        tgrid = tgrid[tgrid <= step_ts[-1] + 1e-12]
        sensor_T = np.array([np.interp(tgrid, step_ts, step_sensors[:, k]) for k in range(n_sensors)])
        return Result(
            times=np.asarray(times), T=np.asarray(Tfields),
            pearlite=np.asarray(fPs), martensite=np.asarray(fMs),
            austenite=np.asarray([1.0 - p - m for p, m in zip(fPs, fMs)]),
            nodes=self.mesh.p.copy(), triangles=self.mesh.t.copy(),
            sensor_times=tgrid, sensor_T=sensor_T,
            sensor_coords=sensor_points, energy_out=self._energy_out,
        )
