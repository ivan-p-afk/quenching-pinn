# %% [markdown]
# # 09. Хранилище временных рядов (демо на DuckDB)
# Разбор MVP-режима: создание БД, загрузка каталога и датчиков, запросы (кривые, скорость,
# сравнение с PINN, минутные агрегаты). Финальная версия — PostgreSQL+TimescaleDB
# (`db/schema.sql`); DuckDB использует идентичную модель (`db/schema_duckdb.sql`).
# Полный проект/обоснование — `docs/ts_storage_design.md`.

# %%
import sys

import duckdb
import matplotlib.pyplot as plt
import pandas as pd

from qpinn.physics.config import project_root

sys.path.insert(0, str(project_root() / "scripts"))
import storage_demo  # noqa: E402

DB = project_root() / "results" / "storage_demo.duckdb"
if not DB.exists():
    DB.parent.mkdir(parents=True, exist_ok=True)
    storage_demo.run_duckdb(str(project_root() / "data" / "processed"), DB)
con = duckdb.connect(str(DB))
RUN, SID = "oil_20_run00", 0   # прогон и центральный датчик
print("DuckDB:", DB)
con.execute("SELECT count(*) AS measurements FROM measurement").df()

# %% [markdown]
# ## Датчики сценария и кривая охлаждения

# %%
print(con.execute("SELECT sensor_id, name, r_m FROM sensor WHERE scenario='oil_20' ORDER BY sensor_id").df())
df = con.execute(f"SELECT time_s, sensor_id, value_c FROM measurement WHERE run_id='{RUN}' ORDER BY ts").df()
fig, ax = plt.subplots(figsize=(8, 4))
for sid, g in df.groupby("sensor_id"):
    ax.plot(g.time_s, g.value_c, lw=0.8, label=f"датчик {sid}")
ax.set_xlabel("t, с"); ax.set_ylabel("T, °C"); ax.set_title(f"Кривая охлаждения {RUN}"); ax.legend(); plt.show()

# %% [markdown]
# ## Скорость охлаждения |dT/dt| (центр)

# %%
rate = con.execute(f"""SELECT time_s, (value_c - lag(value_c) OVER (ORDER BY ts))
          /nullif(time_s - lag(time_s) OVER (ORDER BY ts),0) AS rate
          FROM measurement WHERE run_id='{RUN}' AND sensor_id={SID} ORDER BY ts""").df()
print("макс |dT/dt| =", round(float(rate.rate.abs().max()), 2), "°C/с")
plt.figure(figsize=(8, 3)); plt.plot(rate.time_s, rate.rate, lw=0.6)
plt.xlabel("t, с"); plt.ylabel("dT/dt, °C/с"); plt.title("Скорость охлаждения (центр)"); plt.grid(alpha=0.3); plt.show()

# %% [markdown]
# ## Сравнение с прогнозом PINN

# %%
cmp = con.execute(f"""SELECT m.time_s, m.value_c AS meas, p.value_c AS pinn
         FROM measurement m JOIN prediction p USING (run_id, sensor_id, time_s)
         WHERE m.run_id='{RUN}' AND m.sensor_id={SID} ORDER BY m.ts""").df()
print(f"MAE PINN vs измерения (центр): {float((cmp.meas - cmp.pinn).abs().mean()):.3f} °C")
plt.figure(figsize=(8, 3))
plt.plot(cmp.time_s, cmp.meas, ".", ms=2, label="измерения")
plt.plot(cmp.time_s, cmp.pinn, "-", lw=1, label="PINN")
plt.xlabel("t, с"); plt.ylabel("T, °C"); plt.legend(); plt.title("Сравнение с прогнозом PINN"); plt.show()

# %% [markdown]
# ## Минутные агрегаты (downsampling; в TimescaleDB — непрерывный агрегат)

# %%
print(con.execute(f"SELECT bucket, round(avg_c,2) AS avg_c, n FROM measurement_1min "
                  f"WHERE run_id='{RUN}' AND sensor_id={SID} ORDER BY bucket").df().to_string(index=False))

# %% [markdown]
# ## Заметки
# - **DuckDB (MVP)** — без внешних сервисов, идентичная модель; удобно для демо/аналитики.
# - **PostgreSQL+TimescaleDB (финальная)** — hypertable по времени + партиционирование по run_id,
#   непрерывные агрегаты, сжатие, retention; запуск демо: `python scripts/storage_demo.py --timescale`
#   (DSN из `QPINN_DB_DSN`). Проект — `docs/ts_storage_design.md`.
