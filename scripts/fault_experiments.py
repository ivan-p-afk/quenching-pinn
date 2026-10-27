"""Эксперименты с отказами датчиков (SPC): базовые линии, ложные тревоги, время обнаружения.

Дизайн (Phase II SPC): сигнал — невязка PINN(номинал) vs датчики прогона.|ΔT|.
Базовые линии по 20 здоровым прогонам: sigma — ВНУТРИ-прогонная естественная
вариативность (mean по прогонам от std по времени). Центр для детекции — собственная
здоровая база прогона (среднее невязки до момента отказа t0). Пределы Шухарта
одностор.: mu_run + 3·sigma; CUSUM одностор. на z=(r−mu_run)/sigma, k=0.5, h=4.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from qpinn.monitoring import cusum, fault_sim, shewhart
from qpinn.physics.config import load_yaml, project_root
from qpinn.registry.catalog import load_manifest, load_sensors


def _pick_data_dir(d):
    if d is not None:
        return d
    for c in ("data/processed", "data/sample"):
        if (project_root() / c / "runs.parquet").exists():
            return c
    return None


def _load_pinn(scenario, data_dir, stale=False):
    from qpinn.pinn.train import load_model, train
    if not stale:
        ck = project_root() / "checkpoints" / f"pinn_{scenario}.pt"
        if ck.exists():
            return load_model(scenario, str(project_root() / "checkpoints"))
    cfg = load_yaml("configs/pinn.yaml")
    cfg["training"].update(epochs=150 if stale else 800, lbfgs_iters=0 if stale else 50)
    ckdir = str(project_root() / "checkpoints" / ("_stale" if stale else ""))
    model, c, _h, _i = train(scenario, data_dir=data_dir, config=cfg, checkpoint_dir=ckdir)
    return model, c


def _sensor_series(model, cfg, scenario, run_id, data_dir, device="cpu"):
    """Вернуть (t, clean_C[ns,nt], tref_C[ns,nt]) — сигналы датчиков и T_PINN (°C)."""
    from qpinn.pinn.data import sensor_positions
    from qpinn.pinn.evaluate import predict_numpy
    sens = load_sensors(run_id, data_dir)
    st = sens["time_s"].values.astype(float)
    cols = [c for c in sens.columns if c != "time_s"]
    pos = sensor_positions(scenario)
    clean, tref = [], []
    for k, col in enumerate(cols):
        clean.append(sens[col].values.astype(float))
        tref.append(predict_numpy(model, np.full(st.size, pos[k][0]), st, cfg, device) - 273.15)
    return st, np.array(clean), np.array(tref), list(cols), np.array([p[0] for p in pos])


def _residual(clean, tref):
    """Невязка |T_PINN − T_sensor|, worst-sensor по времени."""
    return np.abs(tref - clean).max(axis=0)


def _detect(t, r, i0, mu_run, sigma, one_sided=True):
    """Шухарт и CUSUM (односторонние, на рост). Возвращает (dt_sh, dt_cu) в отсчётах."""
    ucl = mu_run + 3.0 * sigma
    sh_alarm = r > ucl
    sh_first = int(np.argmax(sh_alarm)) if sh_alarm.any() else -1
    cu = cusum.run(r, np.full(r.size, mu_run), np.full(r.size, sigma), k=0.5, h=4.0)
    cu_first = cu["first_alarm"]
    def rel(first):
        if first < 0:
            return -1
        return int(first - i0) if first >= i0 else 0  # тревога до/в момент t0 -> 0
    return rel(sh_first), rel(cu_first), sh_first, cu_first, ucl


def _contract_caught(times, measured, ref, gap, sigma=1.0):
    from qpinn.contracts.checks import ContractViolation, check_sensor_signal
    try:
        check_sensor_signal(times, np.asarray(measured)[None, :], np.asarray(gap, bool)[None, :],
                            np.asarray(ref)[None, :], sigma_C=sigma)
        return False
    except ContractViolation:
        return True


def main(argv=None) -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="SPC: отказы датчиков (Шухарт/CUSUM/контракты)")
    ap.add_argument("--scenario", default="oil_20")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--t0", type=float, default=20.0, help="момент начала отказа, с")
    args = ap.parse_args(argv)

    data_dir = _pick_data_dir(args.data_dir)
    man = load_manifest(data_dir)
    runs = sorted(man[man["scenario"] == args.scenario]["run_id"].tolist())
    model, cfg = _load_pinn(args.scenario, data_dir)

    # --- невязки 20 здоровых прогонов ---
    R, clean_ref = [], None
    for rid in runs:
        st, cl, tref, cols, pos = _sensor_series(model, cfg, args.scenario, rid, data_dir)
        R.append(_residual(cl, tref))
        if clean_ref is None:
            clean_ref = (cl, tref, cols, pos)
    R = np.array(R)  # (n_runs, nt)
    i0 = int(np.argmin(np.abs(st - args.t0)))

    # --- базовая линия: внутри-прогонная sigma (естественная вариативность) ---
    sigma_pool = float(np.mean([row.std() for row in R]))
    mu_fleet = R.mean(axis=0)
    print(f"Базовые линии: {len(runs)} здоровых прогонов | sigma(внутр.)={sigma_pool:.3f} °C | "
          f"mu_fleet={mu_fleet.mean():.2f} °C")

    # --- ложные тревоги на здоровых (центр = собственное среднее до i0) ---
    fp_sh, fp_cu = [], []
    for row in R:
        mu_run = float(row[:i0].mean())
        dsh, dcu, _a, _b, _u = _detect(st, row, i0, mu_run, sigma_pool)
        fp_sh.append(dsh >= 0)
        fp_cu.append(dcu >= 0)
    print(f"Ложные тревоги на 20 здоровых: Шухарт {np.mean(fp_sh):.0%}, CUSUM {np.mean(fp_cu):.0%}")

    # --- отказы на прогоне #1 ---
    rid = runs[1] if len(runs) > 1 else runs[0]
    _st, clean, tref, cols, posr = _sensor_series(model, cfg, args.scenario, rid, data_dir)
    r_clean = _residual(clean, tref)
    mu_run = float(r_clean[:i0].mean())  # здоровая база прогона до t0
    cleanC = clean[0]                     # центр, °C
    refC = tref[0]                        # опорный PINN, °C
    gap0 = np.zeros(st.size, bool)

    rows = []
    def add(name, faulted_C, gap, note=""):
        res = np.abs(refC - faulted_C)
        dsh, dcu, _a, _b, _u = _detect(st, res, i0, mu_run, sigma_pool)
        con = _contract_caught(st, faulted_C, refC, gap)
        rows.append({"fault": name, "shewhart": dsh, "cusum": dcu, "contract": con, "note": note})

    add("stuck", fault_sim.stuck(cleanC, st, args.t0), gap0, "залипший датчик")
    add("drift_0.05", fault_sim.drift(cleanC, st, args.t0, rate=0.05), gap0, "дрейф +0.05 °C/с")
    add("outliers", fault_sim.outliers(cleanC, st, args.t0, n=10, mag=40.0), gap0, "выбросы ±40 °C")
    fx, gx = fault_sim.dropout(cleanC, st, args.t0, length=15)
    add("dropout", np.nan_to_num(fx, nan=float(np.nanmean(cleanC))), gx, "пропадание 15 отсч.")

    w = sorted(man[man["scenario"] == "water_20"]["run_id"].tolist())
    if w:
        wcol = [c for c in load_sensors(w[0], data_dir).columns if c != "time_s"][0]
        water = load_sensors(w[0], data_dir)[wcol].values.astype(float)
        if water.size == cleanC.size:
            add("medium_swap", fault_sim.medium_swap(water), gap0, "масло→вода")

    smodel, scfg = _load_pinn(args.scenario, data_dir, stale=True)
    _s2, c2, t2, _c3, _p3 = _sensor_series(smodel, scfg, args.scenario, rid, data_dir)
    res_deg = np.abs(t2[0] - cleanC)
    dsh, dcu, _a, _b, _u = _detect(st, res_deg, 0, mu_run, sigma_pool)
    rows.append({"fault": "model_degradation", "shewhart": dsh, "cusum": dcu, "contract": False,
                 "note": "старый чекпоинт (150 эп.)"})

    df = pd.DataFrame(rows)
    out_dir = project_root() / "results" / "monitoring"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "fault_table.csv", index=False)
    print("\nВремя обнаружения (отсчёты 0.1 с; −1 = не обнаружено; 0 = мгновенно/до t0):")
    print(df.to_string(index=False))
    print(f"Сохранено: {out_dir}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(12, 7))
        for j, (nm, fx) in enumerate([("дрейф +0.05 °C/с", fault_sim.drift(cleanC, st, args.t0)),
                                      ("выбросы ±40 °C", fault_sim.outliers(cleanC, st, args.t0, n=10))]):
            res = np.abs(refC - fx)
            ucl = mu_run + 3.0 * sigma_pool
            ax = axes[0, j]
            ax.plot(st, res, lw=0.8, label="невязка")
            ax.axhline(ucl, color="r", ls="--", lw=0.9, label="UCL (Шухарт)")
            ax.axhline(mu_run, color="k", ls=":", lw=0.7, label="mu_run")
            ax.axvline(args.t0, color="g", lw=1.0, ls=":")
            ax.set_title(nm); ax.set_xlabel("t, с"); ax.set_ylabel("|ΔT|, °C"); ax.legend(fontsize=7)
            cu = cusum.run(res, np.full(res.size, mu_run), np.full(res.size, sigma_pool))
            ax2 = axes[1, j]
            ax2.plot(st, cu["cp"], label="C+")
            ax2.axhline(4.0, color="r", ls="--", lw=0.9, label="h=4")
            ax2.axvline(args.t0, color="g", lw=1.0, ls=":")
            ax2.set_title("CUSUM (одностор.)"); ax2.set_xlabel("t, с"); ax2.set_ylabel("C+"); ax2.legend(fontsize=7)
        fig.suptitle(f"SPC {args.scenario}: невязка и CUSUM (t0={args.t0:.0f} с)")
        fig.tight_layout()
        fig.savefig(out_dir / "control_charts.png", dpi=110)
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        print(f"(график не построен: {exc})")


if __name__ == "__main__":
    main()
