# %% [markdown]
# # 08. Интерактивный дашборд (ipywidgets)
# Цифровой двойник quenching-pinn: выбор сценария (среда + T ванны), прогона, what-if
# параметров, профилей и SPC-статуса. **Без переобучения** — чекпоинты из `checkpoints/`
# по ключу «среда+T ванны» (1D) / зональные (2D). Если чекпоинта нет — подсказка запустить
# `scripts/train_all.py --all`. Свойства — в конце ноутбука.

# %%
# %matplotlib widget
import warnings; warnings.filterwarnings("ignore")
import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as W
from IPython.display import display
from qpinn.physics.config import load_htc, project_root
from qpinn.physics.htc import heat_transfer_coefficient
from qpinn.pinn.train import load_model
from qpinn.pinn.train2d import load_model_2d, predict_numpy_2d
from qpinn.pinn.evaluate import predict_numpy
from qpinn.pinn.data import sensor_positions
from qpinn.registry.catalog import get_run, load_manifest, load_sensors
from qpinn.monitoring import cusum, shewhart

DATA = "data/processed"
MAN = load_manifest(DATA)
CACHE = {}
PREFIX = {"Масло И-20": "oil_", "Вода": "water_", "Полимер": "polymer_"}
MEDIUM = {"Масло И-20": "oil_i20", "Вода": "water", "Полимер": "polymer"}
print("ipywidgets", W.__version__, "| прогонов в каталоге:", len(MAN))

# %%
def scenario_of(label, bath, two_d):
    """Имя сценария по (среда, T ванны, 1D/2D). 2D -> зональный (вода 40/60)."""
    return f"zonal_water_{bath}" if two_d else f"{PREFIX[label]}{bath}"


def runs_of(sc):
    """Список run_id сценария (по возрастанию; run00 — номинал)."""
    if "scenario" not in MAN:
        return []
    return sorted(MAN[MAN["scenario"] == sc]["run_id"].tolist())


def load_pinn(sc, two_d):
    """Загрузить чекпоинт по ключу; (None, None), если нет."""
    fn = f"pinn2d_{sc}.pt" if two_d else f"pinn_{sc}.pt"
    if not (project_root() / "checkpoints" / fn).exists():
        return None, None
    ckdir = str(project_root() / "checkpoints")
    return load_model_2d(sc, ckdir) if two_d else load_model(sc, ckdir)

# %%
def residual_series(model, cfg, sc, run_id, two_d):
    """Невязки |T_PINN − T_sensor| по времени на каждый датчик."""
    sens = load_sensors(run_id, DATA)
    st = sens["time_s"].values.astype(float)
    cols = [c for c in sens.columns if c != "time_s"]
    pos = sensor_positions(sc)
    res = []
    for k, col in enumerate(cols):
        Tt = sens[col].values + 273.15
        if two_d:
            Tp = predict_numpy_2d(model, np.full(st.size, pos[k][0]), np.full(st.size, pos[k][1]), st, cfg, "cpu")
        else:
            Tp = predict_numpy(model, np.full(st.size, pos[k][0]), st, cfg, "cpu")
        res.append(np.abs(Tp - Tt))
    return st, np.array(res), pos


def baseline_for(model, cfg, sc, two_d):
    """Базовые пределы (mu, sigma) по 20 здоровым прогонам; кэш."""
    key = ("base", sc, two_d)
    if key in CACHE:
        return CACHE[key]
    R = np.array([residual_series(model, cfg, sc, r, two_d)[1].max(axis=0) for r in runs_of(sc)])
    mu = R.mean(axis=0)
    sig = (R.std(axis=0) if R.shape[0] > 1 else np.ones(R.shape[1])) + 1e-6
    CACHE[key] = (mu, sig)
    return mu, sig


def spc_status(model, cfg, sc, run_id, two_d):
    """SPC-индикатор: норма / предупреждение / нарушение."""
    res = residual_series(model, cfg, sc, run_id, two_d)[1].max(axis=0)
    mu, sig = baseline_for(model, cfg, sc, two_d)
    if shewhart.run(res, mu, sig)["alarm"].any() or cusum.run(res, mu, sig)["alarm"].any():
        return "НАРУШЕНИЕ"
    return "ПРЕДУПРЕЖДЕНИЕ" if bool((res > mu + 2 * sig).any()) else "НОРМА"

# %%
w_medium = W.Dropdown(options=list(PREFIX), description="Среда:")
w_bath = W.Dropdown(options=[20, 40, 60], description="T ванны,°C:")
w_run = W.Dropdown(options=[], description="Прогон:")
w_t0 = W.FloatSlider(value=900, min=880, max=920, step=1, description="T0,°C:")
w_htc = W.FloatSlider(value=1.0, min=0.9, max=1.1, step=0.01, description="HTC×:")
w_noise = W.FloatSlider(value=0.0, min=0.0, max=5.0, step=0.5, description="шум,°C:")
w_time = W.FloatSlider(value=10, min=0, max=60, step=1, description="момент,с:")
w_2d = W.ToggleButton(value=False, description="2D (зональный)")
w_btn = W.Button(description="Построить", button_style="primary")
out_params = W.Output(); out_fig = W.Output(); out_status = W.Output()

# %%
def refresh(*_):
    """Обновить список прогонов и показать параметры выбранного (из манифеста)."""
    sc = scenario_of(w_medium.value, w_bath.value, w_2d.value)
    runs = runs_of(sc)
    w_run.options = runs
    if runs:
        w_run.value = runs[0]
    with out_params:
        out_params.clear_output()
        if not runs:
            print(f"нет прогонов для сценария «{sc}» (2D — только вода 40/60)")
            return
        rec = get_run(w_run.value, DATA)
        print(f"сценарий={sc} | medium={rec['medium']} | bath={rec['bath_C']}°C | T0={rec['T0_C']}°C | "
              f"htc_scale={rec['htc_scale']} | noise={rec['noise_sigma_C']}°C | nominal={rec['nominal']}")


for _w in (w_medium, w_bath, w_2d, w_run):
    _w.observe(refresh, "value")

# %%
def draw(model, cfg, sc, run_id, time_s, two_d):
    """Нарисовать T(t), профиль/поле T(r[,z]) и кривую h(T)."""
    sens = load_sensors(run_id, DATA)
    st = sens["time_s"].values.astype(float)
    cols = [c for c in sens.columns if c != "time_s"]
    pos = sensor_positions(sc)
    fig.clf()
    a1 = fig.add_subplot(1, 3, 1)
    for k, col in enumerate(cols):
        if two_d:
            Tp = predict_numpy_2d(model, np.full(st.size, pos[k][0]), np.full(st.size, pos[k][1]), st, cfg, "cpu") - 273.15
        else:
            Tp = predict_numpy(model, np.full(st.size, pos[k][0]), st, cfg, "cpu") - 273.15
        a1.plot(st, sens[col].values, ".", ms=2, label=f"данные r={pos[k][0] * 1e3:.0f}мм")
        a1.plot(st, Tp, "-", lw=1, label=f"PINN r={pos[k][0] * 1e3:.0f}мм")
    a1.set_xlabel("t,с"); a1.set_ylabel("T,°C"); a1.set_title("T(t): данные vs PINN"); a1.legend(fontsize=6)
    a2 = fig.add_subplot(1, 3, 2)
    if two_d:
        rg = np.linspace(0, 0.005, 50); zg = np.linspace(0, 0.1, 80)
        RR, ZZ = np.meshgrid(rg, zg, indexing="ij")
        TT = predict_numpy_2d(model, RR.ravel(), ZZ.ravel(), np.full(RR.size, time_s), cfg, "cpu").reshape(RR.shape) - 273.15
        im = a2.pcolormesh(zg * 1e3, rg * 1e3, TT, shading="auto", cmap="inferno")
        a2.axvline(40, color="cyan", ls="--", lw=1); fig.colorbar(im, ax=a2)
        a2.set_xlabel("z,мм"); a2.set_ylabel("r,мм"); a2.set_title(f"T(r,z) t={time_s:.0f}с")
    else:
        rg = np.linspace(0, 0.005, 50)
        a2.plot(rg * 1e3, predict_numpy(model, rg, np.full(rg.size, time_s), cfg, "cpu") - 273.15)
        a2.set_xlabel("r,мм"); a2.set_ylabel("T,°C"); a2.set_title(f"T(r) t={time_s:.0f}с")
    a3 = fig.add_subplot(1, 3, 3)
    pars = load_htc()[MEDIUM[w_medium.value]]
    dT = np.linspace(0, 900, 300)
    a3.plot(dT, heat_transfer_coefficient(293.15 + dT, 293.15, pars) * w_htc.value)
    a3.set_xlabel("ΔT,K"); a3.set_ylabel("h,Вт/м²K"); a3.set_title(f"h(T), HTC×{w_htc.value:.2f}")
    fig.tight_layout(); fig.canvas.draw_idle()

# %%
def build(_=None):
    """Построить всё по текущим виджетам (без переобучения)."""
    sc = scenario_of(w_medium.value, w_bath.value, w_2d.value)
    model, cfg = load_pinn(sc, w_2d.value)
    with out_status:
        out_status.clear_output()
        if model is None:
            print(f"Нет чекпоинта для «{sc}». Запусти: python scripts/train_all.py --all")
            return
        cfg2 = dict(cfg); cfg2["T0"] = w_t0.value + 273.15  # what-if по T0 (денорм.)
        res = residual_series(model, cfg2, sc, w_run.value, w_2d.value)[1]
        mae = float(res.mean())
        status = spc_status(model, cfg2, sc, w_run.value, w_2d.value)
        draw(model, cfg2, sc, w_run.value, w_time.value, w_2d.value)
        print(f"прогон={w_run.value} | MAE={mae:.2f} °C | SPC: {status}")


w_btn.on_click(build)

# %%
ui = W.VBox([W.HBox([w_medium, w_bath, w_2d]), W.HBox([w_run, w_t0]),
             W.HBox([w_htc, w_noise, w_time, w_btn]), out_params, out_fig, out_status])
with out_fig:
    fig = plt.figure(figsize=(13, 6.5))
display(ui)
refresh()
build()

# %% [markdown]
# ## Виджеты
# - **Среда** — масло И-20 / вода / полимер; **T ванны** — 20/40/60 °C; **Прогон** — run_id
#   из каталога (по умолчанию номинал run00); рядом показаны его параметры (из манифеста).
# - **T0** — сдвигает PINN-прогноз через денормализацию; **HTC×** — масштабирует кривую h(T);
#   **шум** — справочно (наложение на данные); **момент,с** — для профиля T(r)/T(r,z).
# - **1D/2D** — 2D только для зональных (вода 40/60): поле T(r,z) с границей зон (z=40 мм).
# - **Построить** — загрузка чекпоинта по ключу «среда+T ванны» без переобучения; MAE и SPC-статус.
