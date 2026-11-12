# %% [markdown]
# # 03. Синтетические данные (M3): схема DOE и номинальные кривые
# 11 сценариев × 20 прогонов = 220. run00 — номинал, 01–19 — вариации (латинский
# гиперкуб). Полный набор: `python scripts/generate_data.py --all`.

# %%
import copy
import tempfile
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from qpinn.data.doe import build_design
from qpinn.data.generator import generate_run
from qpinn.physics.config import load_material, load_yaml, project_root
from qpinn.registry.catalog import load_sensors
from qpinn.contracts import ContractViolation

runs, doe = build_design()
df = pd.DataFrame([vars(r) for r in runs])
print("прогонов:", len(df), "| номинальных:", int(df["nominal"].sum()), "| сценариев:", df["scenario"].nunique())
df[["run_id", "scenario", "T0_C", "transfer_s", "htc_scale", "bath_C", "noise_sigma_C", "nominal"]].head(8)

# %% [markdown]
# ## Факторы DOE и покрытие латинского гиперкуба (сценарий water_20)

# %%
cfg = load_yaml("configs/doe.yaml")
print("факторы:", list(cfg["factors"].keys()))
w = df[df["scenario"] == "water_20"]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.5))
axs[0].scatter(w["T0_C"], w["transfer_s"]); axs[0].set_xlabel("T0, °C"); axs[0].set_ylabel("перенос, с")
axs[1].scatter(w["transfer_s"], w["htc_scale"]); axs[1].set_xlabel("перенос, с"); axs[1].set_ylabel("htc_scale")
axs[2].scatter(w["bath_C"], w["noise_sigma_C"]); axs[2].set_xlabel("T_bath, °C"); axs[2].set_ylabel("σ, °C")
fig.suptitle("LHS-вариации сценария water_20"); fig.tight_layout(); plt.show()

# %% [markdown]
# ## 9 номинальных кривых T(t) (по среде и T ванны)
# Генерируются на лету (coarser-сетка для скорости) во временный каталог.

# %%
local = copy.deepcopy(doe)
mat = load_material()
tmp = Path(tempfile.mkdtemp())
proc = project_root() / "data" / "processed" / "sensors"


def _sensor_df(run):
    """Датчики номинала: из каталога (data/processed) или генерация (с перехватом контрактов)."""
    if (proc / f"{run.run_id}.parquet").exists():
        return load_sensors(run.run_id, "data/processed")
    try:
        generate_run(run, local, tmp, material=mat, field_hz_override=1.0)
        return pd.read_parquet(tmp / "sensors" / f"{run.run_id}.parquet")
    except ContractViolation as exc:
        print(f"{run.scenario}: пропуск генерации ({str(exc)[:70]})")
        return None


nominal_base = [r for r in runs if r.nominal and not r.zonal]
plt.figure(figsize=(10, 5))
for r in nominal_base:
    s = _sensor_df(r)
    if s is not None:
        plt.plot(s["time_s"], s["T_mid_C"], label=r.scenario)
plt.xlabel("t, с"); plt.ylabel("T (r=4 мм), °C"); plt.legend(fontsize=7, ncol=2)
plt.title("9 номинальных сценариев"); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.show()

# %% [markdown]
# ## Влияние вариаций (пример: water_20 — время переноса и множитель HTC)

# %%
w_runs = [r for r in runs if r.scenario == "water_20"][1:6]
plt.figure(figsize=(10, 5))
for r in w_runs:
    s = _sensor_df(r)
    if s is not None:
        plt.plot(s["time_s"], s["T_mid_C"], label=f"{r.run_id} (пер={r.transfer_s:.1f} с, h×{r.htc_scale:.2f})")
plt.xlabel("t, с"); plt.ylabel("T (r=4 мм), °C"); plt.legend(fontsize=7)
plt.title("Влияние вариаций (water_20)"); plt.grid(True, alpha=0.3); plt.tight_layout(); plt.show()

# %%
import shutil
shutil.rmtree(tmp, ignore_errors=True)
print("демо-данные удалены; полный набор: python scripts/generate_data.py --all")
