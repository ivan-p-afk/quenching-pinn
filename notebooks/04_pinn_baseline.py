# %% [markdown]
# # 04. PINN-суррогат (M4): обучение и оценка на номинальном прогоне
# Сеть 6×64 (tanh), вход (r, t) нормированные на (R, t_end), выход T. Лоссы:
# невязка PDE (1D-радиальная, источник q_фаз из FEM), НУ, ГУ 3-го рода (кипение),
# данные датчиков; адаптивные веса (GradNorm-lite). Adam (косинус) + L-BFGS.
#
# Полное обучение всех сценариев: `python scripts/train_all.py --all --epochs 2000`.

# %%
import copy

import numpy as np
import matplotlib.pyplot as plt
import torch

from qpinn.physics.config import load_yaml, project_root
from qpinn.pinn.data import load_training_data
from qpinn.pinn.evaluate import evaluate_scenario, predict_numpy
from qpinn.pinn.train import train


def pick_data_dir():
    for c in ("data/processed", "data/sample"):
        if (project_root() / c / "runs.parquet").exists():
            return c
    return None


DATA = pick_data_dir()
print("данные:", DATA, "| устройство:", "cuda" if torch.cuda.is_available() else "cpu")

# %% [markdown]
# ## Конфигурация

# %%
cfg = copy.deepcopy(load_yaml("configs/pinn.yaml"))
cfg

# %% [markdown]
# ## Обучение PINN на oil_20/run00 (Adam + L-BFGS)
# Для демонстрации — 1200 эпох Adam + 150 итераций L-BFGS (≈1.5 мин на CPU).

# %%
cfg["training"].update(epochs=1200, lbfgs_iters=150, checkpoint_every=300)
model, scfg, hist, info = train("oil_20", epochs=1200, data_dir=DATA, config=cfg)
info

# %% [markdown]
# ## Кривые лоссов (лог-шкала)

# %%
for k in ("total", "pde", "ic", "bc", "data"):
    plt.plot(hist[k], label=k)
plt.yscale("log")
plt.xlabel("эпоха")
plt.ylabel("лосс")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Поле T(r, t): PINN против FEM

# %%
d = load_training_data("oil_20", DATA)
r = np.linspace(0.0, d["R"], 80)
t = np.linspace(0.0, d["t_end"], 120)
RR, TT = np.meshgrid(r, t, indexing="ij")
Tp = predict_numpy(model, RR.ravel(), TT.ravel(), scfg, "cpu").reshape(RR.shape) - 273.15
Tf = d["T_interp"](np.column_stack([TT.ravel(), RR.ravel()])).reshape(RR.shape) - 273.15
fig, axs = plt.subplots(1, 3, figsize=(15, 4))
for ax, Z, title, cmap in zip(axs, [Tp, Tf, np.abs(Tp - Tf)],
                              ["PINN, °C", "FEM, °C", "|ошибка|, K"], ["inferno", "inferno", "viridis"]):
    im = ax.pcolormesh(t, r * 1e3, Z, shading="auto", cmap=cmap)
    ax.set_xlabel("t, с")
    ax.set_ylabel("r, мм")
    ax.set_title(title)
    fig.colorbar(im, ax=ax)
fig.tight_layout()
plt.show()
print(f"MAE поля vs FEM: {np.abs(Tp - Tf).mean():.3f} K | max: {np.abs(Tp - Tf).max():.2f} K")

# %% [markdown]
# ## Кривые датчиков: PINN против измерений

# %%
st = d["sensor_time"]
for k, (rr, name) in enumerate(zip(d["sensor_r"], ["центр r=0", "r=4 мм"])):
    Tp_s = predict_numpy(model, np.full(st.size, rr), st, scfg, "cpu") - 273.15
    plt.plot(st, d["sensor_T"][k] - 273.15, ".", ms=2, label=f"{name}: измерения")
    plt.plot(st, Tp_s, "-", lw=1.2, label=f"{name}: PINN")
plt.xlabel("t, с")
plt.ylabel("T, °C")
plt.legend(fontsize=8)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## MAE на датчиках: номинал и таблица робастности по прогонам сценария
# Модель обучена на run00; остальные прогоны сценария — вариации DOE (перенос,
# htc_scale, T ванны, шум). Таблица показывает переносимость номинальной модели.

# %%
df, summ = evaluate_scenario(model, scfg, "oil_20", data_dir=DATA)
nom = float(df.loc[df["nominal"], "MAE_C"].iloc[0]) if df["nominal"].any() else float("nan")
print(f"MAE на номинале (run00): {nom:.2f} °C  (порог M4: ≤ 5 °C)")
print(f"MAE по прогонам: {summ['mean_C']:.2f} ± {summ['std_C']:.2f} °C  (n={summ['n']})")
df.head(25)

# %% [markdown]
# ## Вывод
# - MAE поля vs FEM ≈ единицы K; MAE на датчиках на номинале ≤ 5 °C (порог M4).
# - Таблица робастности — mean±std MAE по прогонам сценария (обучение на run00).
# - Полное обучение всех 11 сценариев: `python scripts/train_all.py --all --epochs 2000`.
