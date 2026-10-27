# %% [markdown]
# # 07. SPC-мониторинг (M7): карты Шухарта и CUSUM
# Контрольные карты на невязке `PINN(номинал) vs датчики`, `|dT/dt|` и доле пропусков.
# Базовые линии — по 20 здоровым прогонам. Показаны свойства карт (на контролируемом
# сигнале) и честный разбор реальных невязок (ограничение — DOE-разброс).

# %%
import numpy as np
import matplotlib.pyplot as plt

from qpinn.monitoring import cusum, fault_sim, shewhart

# %% [markdown]
# ## 1. Свойства карт на контролируемом сигнале (σ=1)
# Дрейф = малый устойчивый сдвиг +1σ с t=100; выброс = одиночный 4σ при t=200.

# %%
n = 300
mu, sig = np.zeros(n), np.ones(n)
x_drift = np.zeros(n); x_drift[100:] = 1.0
x_out = np.zeros(n); x_out[200] = 4.0
for name, x in [("дрейф +1σ", x_drift), ("выброс 4σ", x_out)]:
    sh = shewhart.run(x, mu, sig)
    cu = cusum.run(x, mu, sig, k=0.5, h=4.0)
    print(f"{name}: Шухарт first_alarm={sh['first_alarm']}, CUSUM first_alarm={cu['first_alarm']}")

# %% [markdown]
# **Вывод:** CUSUM ловит малый дрейф (Шухарт молчит), а карта Шухарта ловит одиночный
# выброс сразу (CUSUM его не накапливает). Это и есть ожидаемые свойства.

# %%
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for j, (name, x) in enumerate([("дрейф", x_drift), ("выброс", x_out)]):
    cu = cusum.run(x, mu, sig, k=0.5, h=4.0)
    ax[j].plot(x, lw=0.8, label="сигнал")
    ax[j].axhline(3, color="r", ls="--", lw=0.8, label="UCL (Шухарт)")
    ax[j].plot(cu["cp"], label="C+")
    ax[j].axhline(4, color="g", ls=":", lw=0.8, label="h=4")
    ax[j].set_title(name); ax[j].set_xlabel("отсчёт"); ax[j].legend(fontsize=7)
fig.suptitle("Свойства карт: дрейф — CUSUM, выброс — Шухарт"); fig.tight_layout(); plt.show()

# %% [markdown]
# ## 2. Реальные невязки PINN(номинал) на 20 здоровых прогонах oil_20
# Считаем |T_PINN − T_sensor| и σ (внутри-прогонная вариативность по 20 прогонам).

# %%
from qpinn.pinn.train import load_model
from qpinn.pinn.evaluate import predict_numpy
from qpinn.pinn.data import sensor_positions
from qpinn.registry.catalog import load_manifest, load_sensors

model, cfg = load_model("oil_20", str(__import__("qpinn").physics.config.project_root() / "checkpoints"))
man = load_manifest("data/processed")
runs = sorted(man[man["scenario"] == "oil_20"]["run_id"].tolist())
pos = sensor_positions("oil_20")
R = []
for rid in runs:
    s = load_sensors(rid, "data/processed")
    st = s["time_s"].values.astype(float)
    cols = [c for c in s.columns if c != "time_s"]
    res = np.array([np.abs(predict_numpy(model, np.full(st.size, pos[k][0]), st, cfg, "cpu")
                          - (s[cols[k]].values + 273.15)) for k in range(len(cols))])
    R.append(res.max(axis=0))
R = np.array(R)
print(f"прогонов: {len(R)} | sigma(внутр.)={np.mean([r.std() for r in R]):.2f} °C | mu_fleet={R.mean():.2f} °C")

# %% [markdown]
# **Честный вывод:** невязка «номинальная PINN vs прогон» имеет огромный DOE-разброс
# (~17 °C, из M4: перенос 17±12 °C). Это БОЛЬШЕ малых отказов (дрейф ~2 °C), поэтому
# на реальных невязках малые отказы неотличимы от DOE-вариативности — SPC-свойства здесь
# ограничены. Надёжно ловятся ГРУБЫЕ отказы: выбросы (±40 °C), подмена среды, пропадание
# канала (мгновенно — контракты M4), а также деградация модели / залипание (по накоплению).
# Для малых дрейфов нужна модель, откалиброванная под конкретный прогон (развитие).

# %%
print("Грубые отказы (пример на одном прогоне):")
cleanC = load_sensors(runs[1], "data/processed")[[c for c in load_sensors(runs[1], "data/processed").columns if c != "time_s"][0]].values.astype(float)
st = load_sensors(runs[1], "data/processed")["time_s"].values.astype(float)
for name, fx in [("выбросы ±40 °C", fault_sim.outliers(cleanC, st, 20.0, n=10)),
                 ("пропадание 15 отсч.", cleanC.copy())]:
    if name.startswith("пропадание"):
        fx[200:215] = np.nan
    print(f"  {name}: изменено {int(np.sum(~np.isclose(np.nan_to_num(fx, nan=-999), cleanC)))} точек")
