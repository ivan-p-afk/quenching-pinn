# %% [markdown]
# # 03b. Браузер датасета (каталог + просмотр прогонов)
# Работает на `data/sample` (2 образца). Для полного набора — `data/processed`
# после `python scripts/generate_data.py --all`.

# %%
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.tri as mtri

from qpinn.registry.catalog import filter_runs, get_run, load_fields, load_manifest, load_sensors

DATA_DIR = "data/sample"
man = load_manifest(DATA_DIR)
print("прогонов в каталоге:", len(man))
man

# %% [markdown]
# ## Фильтры каталога

# %%
print("сценарии:", sorted(man["scenario"].unique()))
print("номинальные:", filter_runs(man, nominal=True)["run_id"].tolist())
filter_runs(man, scenario="water_20")[["run_id", "medium", "bath_C", "T0_C", "transfer_s", "htc_scale", "noise_sigma_C"]]

# %% [markdown]
# ## Просмотр прогонов: параметры, кривые датчиков, превью поля T(r,z), метаданные

# %%
for run_id in man["run_id"]:
    rec = get_run(run_id, DATA_DIR)
    print(f"\n=== {run_id} ===")
    print({k: rec[k] for k in ["scenario", "medium", "bath_C", "T0_C", "transfer_s", "htc_scale", "noise_sigma_C", "seed", "nominal"]})
    print("checksum:", rec["checksum"][:16], "| git:", rec["git_hash"], "| generated:", rec["generated_at"])
    s = load_sensors(run_id, DATA_DIR)
    g = load_fields(run_id, DATA_DIR)
    nodes = np.asarray(g["nodes"][:]); tri = np.asarray(g["triangles"][:]); T = np.asarray(g["T"][:]); tarr = np.asarray(g["time"][:])
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for c in s.columns[1:]:
        axs[0].plot(s["time_s"], s[c], label=c)
    axs[0].set_xlabel("t, с"); axs[0].set_ylabel("T, °C"); axs[0].legend(); axs[0].grid(True, alpha=0.3); axs[0].set_title("Датчики")
    tm = mtri.Triangulation(nodes[0] * 1e3, nodes[1] * 1e3, tri.T)
    tp = axs[1].tripcolor(tm, T[-1], shading="gouraud", cmap="inferno")
    axs[1].set_xlabel("r, мм"); axs[1].set_ylabel("z, мм"); fig.colorbar(tp, ax=axs[1], label="T, °C")
    axs[1].set_title(f"T(r,z), t={tarr[-1]:.0f} с")
    fig.tight_layout(); plt.show()
