# %% [markdown]
# # 02. Эталонный FEM-решатель (осесимметричная задача)
#
# Пруток стали 45 Ø10 мм, L=100 мм. Смочена боковая поверхность r=R (торцы
# теплоизолированы — приближение длинного прутка). Режим кипения — по локальной
# температуре поверхности; охлаждение радиальное (сбоку к центру).
# `qpinn.solver.fem_solver.FEMSolver`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from qpinn.physics.config import load_htc
from qpinn.physics.htc import heat_transfer_coefficient
from qpinn.solver.fem_solver import FEMSolver

# %% [markdown]
# ## Параметры ноутбука (среда / длительность / моменты отображения)
# Меняйте эти значения — графики перестроятся при перезапуске ядра (Run All).

# %%
MEDIUM = "water"            # "water" | "oil_i20" | "polymer"
T_END = 80.0                # длительность расчёта, с
SHOW_TIMES = [10.0, 70.0]   # моменты (с) для профиля T(r) и поля T(r,z)

# %% [markdown]
# ## Слабая форма (осесимметрия, множитель 2πr сокращён)
#
# $$\int_\Omega \rho c_p \frac{\partial T}{\partial t}\,v\,r\,dA
#   = -\int_\Omega \lambda\,\nabla T\cdot\nabla v\,r\,dA
#   + \int_\Omega q_{\text{фаз}}\,v\,r\,dA
#   - \int_\Gamma h(T)(T-T_\infty)\,v\,r\,ds$$
#
# Ось $r=0$ — симметрия; на боковой $\Gamma$ ($r=R$) — ГУ 3-го рода с единой
# кривой кипения $h(T_{\text{пов}})$; $q_{\text{фаз}}=\rho\sum L_k\dot f_k$.

# %%
solver = FEMSolver(nr=10, nz=60, adiabatic_ends=True, medium=MEDIUM)
res = solver.solve(t_end=T_END, field_hz=2.0, sensor_hz=10.0)
print("среда:", solver.medium, "| узлов:", solver.N, "| шагов поля:", len(res.times))

# %% [markdown]
# ## Температура поверхности и центра T(t)

# %%
plt.figure(figsize=(8, 4.5))
labels = ["центр (r=0)", "поверхность (r=R)"]
for k in range(res.sensor_T.shape[0]):
    plt.plot(res.sensor_times, res.sensor_T[k] - 273.15, label=labels[k])
plt.xlabel("t, с"); plt.ylabel("T, °C"); plt.legend(); plt.grid(True, alpha=0.3)
plt.title("Остывание: поверхность (сбоку) и центр"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## Профиль T(r) в середине длины в заданные моменты — охлаждение сбоку к центру

# %%
L, R = solver.L, solver.R
r, z = res.nodes
mid = np.isclose(z, L / 2)
rm = r[mid]
order = np.argsort(rm)

def _nearest(t):
    return int(np.argmin(np.abs(res.times - t)))

idx_show = [_nearest(t) for t in SHOW_TIMES]
plt.figure(figsize=(8, 4.5))
for ti in idx_show:
    plt.plot(rm[order] * 1e3, res.T[ti][mid][order] - 273.15, label=f"t={res.times[ti]:.0f} с")
plt.xlabel("r, мм"); plt.ylabel("T, °C"); plt.legend(); plt.grid(True, alpha=0.3)
plt.title("Профиль T(r) в середине прутка"); plt.tight_layout(); plt.show()

# %% [markdown]
# ## Поле T(r,z) в заданные моменты (изотермы вертикальны — радиальное охлаждение)

# %%
tri = mtri.Triangulation(r * 1e3, z * 1e3, res.triangles.T)
ncol = len(idx_show)
fig, axes = plt.subplots(1, ncol, figsize=(4.5 * ncol, 8))
axes = np.atleast_1d(axes)
for ax, ti in zip(axes, idx_show):
    tp = ax.tripcolor(tri, res.T[ti] - 273.15, shading="gouraud", cmap="inferno")
    ax.set_title(f"t={res.times[ti]:.0f} с"); ax.set_xlabel("r, мм"); ax.set_ylabel("z, мм")
    fig.colorbar(tp, ax=ax, label="T, °C")
fig.tight_layout(); plt.show()

# %% [markdown]
# ## Фазовые доли в конце расчёта (мартенсит / перлит)
# Для стали 45 в воде — преимущественно мартенсит (быстрое охлаждение).

# %%
fig, axes = plt.subplots(1, 2, figsize=(9, 7))
for ax, field, name in [(axes[0], res.martensite[-1], "мартенсит"), (axes[1], res.pearlite[-1], "перлит")]:
    tp = ax.tripcolor(tri, field, shading="gouraud", cmap="viridis", vmin=0, vmax=1)
    ax.set_title(name); ax.set_xlabel("r, мм"); ax.set_ylabel("z, мм")
    fig.colorbar(tp, ax=ax)
fig.tight_layout(); plt.show()

# %% [markdown]
# ## Кривые кипения h(T_поверхности) для сред

# %%
media = load_htc()
T_C = np.linspace(20.0, 880.0, 400)
plt.figure(figsize=(9, 5))
for params in media.values():
    plt.plot(T_C, heat_transfer_coefficient(T_C + 273.15, solver.T_bath, params), label=params.label)
plt.xlabel("T_поверхности, °C"); plt.ylabel("h, Вт/(м²·К)")
plt.title("Кривые кипения h(T) для сред"); plt.legend(); plt.grid(True, alpha=0.3)
plt.tight_layout(); plt.show()
