# %% [markdown]
# # 06. 2D осесимметричная PINN (r,z,t): зональные сценарии
# Сеть 8×128, вход (r,z,t). Лоссы: невязка 2D-осесимметричной теплопроводности,
# НУ, ГУ на боковой поверхности с h(z) из boiling_zones, адиабатические торцы,
# данные (датчики + редкие снимки поля). Проверяем, что модель «видит» границу зон.
# Полное обучение: `python scripts/train_2d.py --all`.

# %%
import numpy as np
import matplotlib.pyplot as plt

from qpinn.physics.config import load_yaml, project_root
from qpinn.pinn.data2d import load_training_data_2d
from qpinn.pinn.train2d import evaluate_2d, field_l2, load_model_2d, predict_numpy_2d, train_2d

SC = "zonal_water_40"
d = load_training_data_2d(SC, "data/processed")
ck_dir = str(project_root() / "checkpoints")
if (project_root() / "checkpoints" / f"pinn2d_{SC}.pt").exists():
    model, cfg = load_model_2d(SC, ck_dir)
    print("загружен чекпоинт pinn2d_%s.pt" % SC)
else:
    print("чекпоинт не найден — обучение демо (800 эпох)")
    import copy
    c2 = copy.deepcopy(load_yaml("configs/pinn_2d.yaml"))
    c2["training"].update(epochs=800)
    model, cfg, hist, info = train_2d(SC, data_dir="data/processed", config=c2)
print("field L2:", round(field_l2(model, cfg, d, "cpu") * 100, 2), "%")

# %% [markdown]
# ## T(r,z) в моменты времени: PINN vs FEM (---- граница зон z=40 мм)

# %%
r, z = d["r_grid"], d["z_grid"]
RR, ZZ = np.meshgrid(r, z, indexing="ij")
times = [2.0, 10.0, 25.0]
fig, axes = plt.subplots(2, len(times), figsize=(4 * len(times), 7))
for j, tt in enumerate(times):
    Tp = predict_numpy_2d(model, RR.ravel(), ZZ.ravel(), np.full(RR.size, tt), cfg, "cpu").reshape(RR.shape) - 273.15
    Tf = d["T_interp"](np.column_stack([np.full(RR.size, tt), RR.ravel(), ZZ.ravel()])).reshape(RR.shape) - 273.15
    for i, (Z, ttl) in enumerate([(Tf, f"FEM t={tt}s"), (Tp, f"PINN t={tt}s")]):
        ax = axes[i, j]
        im = ax.pcolormesh(z * 1e3, r * 1e3, Z, shading="auto", cmap="inferno")
        ax.axvline(40.0, color="cyan", lw=1.0, ls="--")
        ax.set_title(ttl, fontsize=9)
        ax.set_xlabel("z, мм")
        ax.set_ylabel("r, мм")
        fig.colorbar(im, ax=ax)
fig.suptitle(f"{SC}: T(r,z) PINN vs FEM (---- граница зон z=40 мм)")
fig.tight_layout()
plt.show()

# %% [markdown]
# ## MAE на датчиках (все 20 прогонов сценария)

# %%
df, summ = evaluate_2d(model, cfg, SC, data_dir="data/processed")
nom = float(df.loc[df["nominal"], "MAE_C"].iloc[0])
print(f"MAE номинал (run00): {nom:.2f} °C | по {summ['n']} прогонам: {summ['mean_C']:.2f} ± {summ['std_C']:.2f} °C")
df.head(25)

# %% [markdown]
# ## Кривые датчиков (номинал): PINN против FEM

# %%
st = d["sensor_time"]
for k in range(d["sensor_r"].size):
    rr, zz = d["sensor_r"][k], d["sensor_z"][k]
    Tp = predict_numpy_2d(model, np.full(st.size, rr), np.full(st.size, zz), st, cfg, "cpu") - 273.15
    plt.plot(st, d["sensor_T"][k] - 273.15, ".", ms=2, label=f"FEM r={rr * 1e3:.1f} мм")
    plt.plot(st, Tp, "-", lw=1.1, label=f"PINN r={rr * 1e3:.1f} мм")
plt.xlabel("t, с")
plt.ylabel("T, °C")
plt.legend(fontsize=8)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Разбор
# - Модель 2D (r,z,t) учитывает h(z); визуализация T(r,z) показывает, ловит ли она
#   перепад на границе зон z=40 мм (верх — устойчивая плёнка, низ — пузырьковое).
# - MAE датчиков и field L2 — в выводе выше (целевые: MAE ≤5–7 °C, L2 ≤3 %).
# - Полное обучение обоих зональных: `python scripts/train_2d.py --all`.
