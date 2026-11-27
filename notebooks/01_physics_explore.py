# %% [markdown]
# # 01. Физика quenching-pinn: свойства, кинетика, HTC
#
# Пруток стали 45 Ø10 мм, охлаждение от 900 °C. Разделы: теплофизические
# свойства, кинетика фазовых превращений, кривые HTC по режимам кипения и
# сводка формул (генерируется из `registry/formulas.py`).

# %%
import matplotlib.pyplot as plt
import numpy as np

from qpinn.physics import htc, kinetics, properties
from qpinn.physics.config import load_htc, load_material, project_root

# %% [markdown]
# ## 1. Теплофизические свойства стали 45: λ(T) и c_p(T)
# Кривые заданы таблично в `configs/steel45.yaml` (°C), внутри — в К.
# Видны провал λ и пик c_p у точки Кюри (~770 °C).

# %%
t_C = np.linspace(20.0, 1000.0, 300)
t_K = t_C + 273.15
lam = properties.thermal_conductivity(t_K)
cp = properties.specific_heat_capacity(t_K)

fig, ax1 = plt.subplots(figsize=(8, 4.5))
ax1.plot(t_C, lam, color="tab:blue", label="λ(T)")
ax1.set_xlabel("T, °C")
ax1.set_ylabel("λ, Вт/(м·К)", color="tab:blue")
ax2 = ax1.twinx()
ax2.plot(t_C, cp, color="tab:red", label="c_p(T)")
ax2.set_ylabel("c_p, Дж/(кг·К)", color="tab:red")
ax1.axvline(770.0, color="gray", ls="--", label="точка Кюри")
ax1.set_title("Свойства стали 45")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## 2. Кинетика фазовых превращений (TTT/CCT + мартенсит)
# Перлит — по C-кривой TTT с инкубацией; мартенсит (Koistinen–Marburger) ниже Ms.
# Быстрая закалка (вода): 900 → 20 °C за ~10 с → преимущественно мартенсит.

# %%
material = load_material()
t = np.linspace(0.0, 10.0, 600)
tK = np.linspace(1173.15, 293.15, 600)
frac = kinetics.phase_fractions(t, tK, material)

plt.figure(figsize=(8, 4.5))
plt.plot(t, frac["austenite"], label="аустенит")
plt.plot(t, frac["pearlite"], label="перлит (диффузионный)")
plt.plot(t, frac["martensite"], label="мартенсит")
plt.xlabel("t, с")
plt.ylabel("доля фазы")
plt.legend()
plt.title("Эволюция фаз при охлаждении")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 3. Кривые HTC по режимам кипения (9 базовых случаев)
# h(ΔT) по средам: масло И-20, вода, полимер. Режимы: конвективный,
# пузырьковый (пик), переходный, плёночный; сшивка гладкая.

# %%
media = load_htc()
dT = np.linspace(1.0, 880.0, 600)
t_bath = 293.15  # 20 °C

plt.figure(figsize=(9, 5))
for params in media.values():
    h = htc.heat_transfer_coefficient(dT + t_bath, t_bath, params)
    plt.plot(dT, h, label=params.label)
plt.xlabel("перегрев ΔT = T_s − T_ванны, К")
plt.ylabel("h, Вт/(м²·К)")
plt.title("Коэффициент теплоотдачи по средам")
plt.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Формулы проекта (рендер `docs/physics_formulas.md`)

# %%
from IPython.display import Markdown, display

md = (project_root() / "docs" / "physics_formulas.md").read_text(encoding="utf-8")
display(Markdown(md))

# %%
