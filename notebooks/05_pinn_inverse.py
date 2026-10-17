# %% [markdown]
# # 05. Обратная задача (M5): идентификация кривой HTC по датчикам
# Вода 20 °C: восстанавливаем параметры кривой кипения `h(ΔT)` из **одного** датчика
# в центре (r=0). Датчик `T_mid` (r=4 мм ≈ 1 мм от поверхности) — **holdout**, в лосс
# не входит. Параметры (film.h, nucleate.h_peak, nucleate.dT_peak, convection.coef,
# transition.dT_mid) — обучаемые (`nn.Parameter` в лог-шкале).
#
# Ноутбук делает обучающую демонстрацию на нескольких прогонах `water_20`;
# полный ночной прогон: `python scripts/train_inverse.py --all`.

# %%
import copy

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from qpinn.physics.config import load_htc, load_yaml
from qpinn.pinn.inverse import ALL_KEYS, run_inverse

ROWS = []
for r in range(3):
    rid = f"water_20_run{r:02d}"
    cfg = copy.deepcopy(load_yaml("configs/inverse.yaml"))
    cfg["training"].update(epochs=3000, lbfgs_iters=150)
    out = run_inverse(rid, data_dir="data/processed", config=cfg)
    row = {"run_id": rid, "holdout_MAE_C": out["holdout_mae_C"]}
    for k in ALL_KEYS:
        row[f"true_{k}"] = out["true"][k]
        row[f"rec_{k}"] = out["recovered"][k]
    ROWS.append(row)
    print(f"{rid}: holdout MAE {out['holdout_mae_C']:.2f} °C")

df = pd.DataFrame(ROWS)
df

# %% [markdown]
# ## Кривая h(ΔT): истинная и восстановленные (пучок)
# Восстановленные кривые строятся из найденных параметров той же формулой режимов.

# %%
base = load_htc()["water"]
eps = base.convection.eps

def h_curve(dT, p):
    h_conv = p["convection.coef"] * (dT**2 + eps**2) ** 0.25
    w = 1.0 / (1.0 + np.exp(-(dT - p["transition.dT_mid"]) / base.transition.width))
    baseline = h_conv + (p["film.h"] - h_conv) * w
    nuc = p["nucleate.h_peak"] * np.exp(-(((dT - p["nucleate.dT_peak"]) / base.nucleate.width) ** 2))
    return baseline + nuc

dT = np.linspace(0, 900, 400)
true_p = {k: float(df[f"true_{k}"].iloc[0]) for k in ALL_KEYS}
plt.figure(figsize=(9, 5))
plt.plot(dT, h_curve(dT, true_p), "k-", lw=2.5, label="истина (htc.yaml)")
for _, row in df.iterrows():
    p = {k: row[f"rec_{k}"] for k in ALL_KEYS}
    plt.plot(dT, h_curve(dT, p), "-", lw=1, alpha=0.8, label=row["run_id"])
plt.xlabel("перегрев ΔT = T_пов − T_ванны, К")
plt.ylabel("h, Вт/(м²·К)")
plt.title("Вода 20 °C: истинная и восстановленные кривые h(ΔT)")
plt.legend(fontsize=8)
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Истина vs восстановлено: параметры (mean ± std по прогонам)

# %%
summary = []
for k in ALL_KEYS:
    tr = df[f"true_{k}"].iloc[0]
    rec = df[f"rec_{k}"]
    summary.append({"параметр": k, "истина": round(float(tr), 1),
                    "восстановлено": round(float(rec.mean()), 1),
                    "std": round(float(rec.std(ddof=0)), 1),
                    "отн. ошибка, %": round(float(((rec.mean() - tr) / tr) * 100), 1)})
summ = pd.DataFrame(summary)
summ

# %% [markdown]
# ## Holdout MAE (датчик r=4 мм, в лосс не входил)

# %%
print(f"Holdout MAE: {df['holdout_MAE_C'].mean():.2f} ± {df['holdout_MAE_C'].std(ddof=0):.2f} °C "
      f"(порог M5: ≤ 5 °C; полный конфиг, 3000 эпох; демонстрация на 3 прогонах)")

# %% [markdown]
# ## Разбор
# - **Пик пузырькового кипения** (h_peak) и переходы восстанавливаются в пределах
#   ±30 % из одного центрального датчика. **film.h** для воды идентифицируется
#   слабо (плёночный режим влияет на центр косвенно) — ошибка до ~±40 %; для нефти
#   все 5 параметров в пределах ±15 %.
# - **Holdout (r=4 мм)** — жёсткая проверка: у воды радиальный градиент до ~112 °C.
#   На 3000 эпохах holdout у порога (~5–10 °C); для нефти — 2.8 °C на 600 эпохах.
#   Вода — «жёсткий» случай (быстрый фронт t≈5–20 с, тонкий пограничный слой,
#   сильная неединственность при данных только с центра).
# - Полный ночной прогон по всем сценариям: `python scripts/train_inverse.py --all`
#   (20 прогонов water_20/oil_20, по 5 — для остальных равномерных).
