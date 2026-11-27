# %% [markdown]
# # 09. Аналитика временных рядов (PostgreSQL + TimescaleDB)
# Данные в БД наполняют: генератор (`scripts/generate_data.py`: run, sensor, measurement)
# и обучение PINN (`scripts/train_all.py`: model_version, prediction). Этот ноутбук
# только читает заполненную БД и строит запросы: кривые охлаждения, скорость |dT/dt|,
# сравнение с PINN, минутные агрегаты. Запуск: `docker compose up -d timescaledb` и
# генерация данных. Проект/обоснование — `docs/ts_storage_design.md`.

# %%
import os

import matplotlib.pyplot as plt
import pandas as pd
import psycopg

DSN = os.environ.get("QPINN_DB_DSN", "postgresql://postgres:postgres@localhost:5432/postgres")
RUN, SENSOR = "oil_20_run00", "T_center"   # прогон и датчик (центр)

con = psycopg.connect(DSN)


def q(sql):
    """Выполнить SQL и вернуть DataFrame."""
    with con.cursor() as cur:
        cur.execute(sql)
        cols = [c.name for c in cur.description]
        return pd.DataFrame(cur.fetchall(), columns=cols)


sid = q(f"SELECT sensor_id FROM sensor WHERE scenario='oil_20' AND name='{SENSOR}' "
        f"ORDER BY sensor_id LIMIT 1")
SID = int(sid.iloc[0, 0])
print("TimescaleDB:", DSN, "| sensor_id:", SID)
q("SELECT count(*) AS measurements FROM measurement")

# %% [markdown]
# ## Датчики сценария и кривая охлаждения

# %%
print(q("SELECT sensor_id, name, r_m FROM sensor WHERE scenario='oil_20' ORDER BY sensor_id"))
df = q(f"SELECT time_s, sensor_id, value_c FROM measurement WHERE run_id='{RUN}' ORDER BY ts")
fig, ax = plt.subplots(figsize=(8, 4))
for s_id, g in df.groupby("sensor_id"):
    ax.plot(g.time_s, g.value_c, lw=0.8, label=f"датчик {s_id}")
ax.set_xlabel("t, с"); ax.set_ylabel("T, °C"); ax.set_title(f"Кривая охлаждения {RUN}"); ax.legend(); plt.show()

# %% [markdown]
# ## Скорость охлаждения |dT/dt| (центр)

# %%
rate = q(f"""SELECT time_s, (value_c - lag(value_c) OVER (ORDER BY ts))
          /nullif(time_s - lag(time_s) OVER (ORDER BY ts),0) AS rate
          FROM measurement WHERE run_id='{RUN}' AND sensor_id={SID} ORDER BY ts""")
print("макс |dT/dt| =", round(float(rate.rate.abs().max()), 2), "°C/с")
plt.figure(figsize=(8, 3)); plt.plot(rate.time_s, rate.rate, lw=0.6)
plt.xlabel("t, с"); plt.ylabel("dT/dt, °C/с"); plt.title("Скорость охлаждения (центр)"); plt.grid(alpha=0.3); plt.show()

# %% [markdown]
# ## Сравнение с прогнозом PINN

# %%
cmp = q(f"""SELECT m.time_s, m.value_c AS meas, p.value_c AS pinn
         FROM measurement m JOIN prediction p USING (run_id, sensor_id, time_s)
         WHERE m.run_id='{RUN}' AND m.sensor_id={SID} ORDER BY m.ts""")
if len(cmp):
    print(f"MAE PINN vs измерения (центр): {float((cmp.meas - cmp.pinn).abs().mean()):.3f} °C")
    plt.figure(figsize=(8, 3))
    plt.plot(cmp.time_s, cmp.meas, ".", ms=2, label="измерения")
    plt.plot(cmp.time_s, cmp.pinn, "-", lw=1, label="PINN")
    plt.xlabel("t, с"); plt.ylabel("T, °C"); plt.legend(); plt.title("Сравнение с прогнозом PINN"); plt.show()
else:
    print("прогнозов PINN нет: обучите модель (scripts/train_all.py) — прогнозы пишутся в БД")

# %% [markdown]
# ## Минутные агрегаты (непрерывный агрегат TimescaleDB)

# %%
print(q(f"SELECT bucket, round(avg_c::numeric,2) AS avg_c, n FROM measurement_1min "
        f"WHERE run_id='{RUN}' AND sensor_id={SID} ORDER BY bucket").to_string(index=False))

# %%
con.close()

# %% [markdown]
# ## Заметки
# - **PostgreSQL + TimescaleDB** — хранилище временных рядов для аналитики: hypertable по времени
#   + партиционирование по `run_id`, непрерывные агрегаты, сжатие, retention.
# - Данные пишутся аддитивно из генератора (`scripts/generate_data.py`) и обучения
#   (`scripts/train_all.py`); чтение проекта остаётся файловым (Parquet/Zarr).
# - Аналитика из консоли: `python scripts/analytics.py`. Проект — `docs/ts_storage_design.md`.
