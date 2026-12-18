"""Абляция: PINN против MLP той же архитектуры без физических лоссов.

Оба варианта используют сеть 6x64 (tanh), один бюджет обучения (Adam + L-BFGS), одни
и те же данные датчиков run00 и один seed. Различие только в функции потерь:
  pinn : pde, ic, bc, data с адаптивными весами (configs/pinn.yaml);
  mlp  : только data (веса pde = ic = bc = 0, адаптивность выключена).

Метрики (по сценарию и seed):
  mae_nominal_C : MAE на датчиках номинального прогона run00 (на нём обучались);
  mae_runs_mean_C / mae_runs_std_C : среднее и выборочное СКО (ddof=1) MAE по всем
      прогонам сценария (перенос модели, обученной на run00);
  l2_rel_K : ||T_nn - T_fem||_2 / ||T_fem||_2 на сетке (r, t), T в кельвинах;
  l2_rel_dT : то же для перегрева T - T_bath (строже, не маскируется уровнем 300 K).

Запуск (из корня репозитория, внутри Docker/окружения проекта):
  python scripts/ablation_mlp.py --scenarios oil_20 water_20 --seeds 0 1 2 \
      --epochs 1200 --lbfgs 150
Результаты: results/ablation/ablation_mlp_runs.csv и ablation_mlp_summary.csv.
Чекпоинты пишутся во временный каталог и не затирают checkpoints/.
"""

from __future__ import annotations

import argparse
import copy
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from qpinn.physics.config import load_yaml, project_root
from qpinn.pinn.data import load_training_data
from qpinn.pinn.evaluate import evaluate_scenario, predict_numpy
from qpinn.pinn.train import train

VARIANTS = ("pinn", "mlp")


def _pick_data_dir(data_dir):
    if data_dir is not None:
        return data_dir
    for cand in ("data/processed", "data/sample"):
        if (project_root() / cand / "runs.parquet").exists():
            return cand
    return None


def _make_config(base: dict, variant: str, seed: int, epochs: int, lbfgs: int) -> dict:
    cfg = copy.deepcopy(base)
    cfg["training"].update(seed=seed, epochs=epochs, lbfgs_iters=lbfgs,
                           checkpoint_every=max(1, epochs))
    if variant == "mlp":
        cfg["losses"]["base_weights"] = {"pde": 0.0, "ic": 0.0, "bc": 0.0,
                                         "data": float(base["losses"]["base_weights"]["data"])}
        cfg["losses"]["adaptive"] = False
    return cfg


def _field_l2(model, scfg, data, nr: int = 80, nt: int = 120) -> tuple[float, float]:
    r = np.linspace(0.0, data["R"], nr)
    t = np.linspace(0.0, data["t_end"], nt)
    RR, TT = np.meshgrid(r, t, indexing="ij")
    Tp = predict_numpy(model, RR.ravel(), TT.ravel(), scfg, "cpu")
    Tf = np.asarray(data["T_interp"](np.column_stack([TT.ravel(), RR.ravel()])))
    l2_k = float(np.linalg.norm(Tp - Tf) / np.linalg.norm(Tf))
    bath = float(data["bath"])
    l2_dt = float(np.linalg.norm((Tp - bath) - (Tf - bath)) / np.linalg.norm(Tf - bath))
    return l2_k, l2_dt


def run_one(scenario, variant, seed, args, data_dir, base_cfg) -> dict:
    cfg = _make_config(base_cfg, variant, seed, args.epochs, args.lbfgs)
    with tempfile.TemporaryDirectory() as tmp:
        model, scfg, hist, info = train(scenario, epochs=args.epochs, data_dir=data_dir,
                                        config=cfg, checkpoint_dir=tmp)
    df, _ = evaluate_scenario(model, scfg, scenario, data_dir=data_dir)
    nominal = df.loc[df["nominal"], "MAE_C"]
    data = load_training_data(scenario, data_dir)
    l2_k, l2_dt = _field_l2(model, scfg, data)
    return {
        "scenario": scenario, "variant": variant, "seed": seed,
        "epochs": args.epochs, "lbfgs_iters": args.lbfgs,
        "mae_nominal_C": float(nominal.iloc[0]) if len(nominal) else float("nan"),
        "mae_runs_mean_C": float(df["MAE_C"].mean()),
        "mae_runs_std_C": float(df["MAE_C"].std(ddof=1)) if len(df) > 1 else 0.0,
        "n_runs": int(len(df)),
        "l2_rel_K": l2_k, "l2_rel_dT": l2_dt,
        "loss_last": float(info["loss_last"]), "seconds": float(info["seconds"]),
    }


def main(argv=None) -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="Абляция PINN vs MLP (без физических лоссов)")
    ap.add_argument("--scenarios", nargs="+", default=["oil_20", "water_20"])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=1200)
    ap.add_argument("--lbfgs", type=int, default=150)
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--out", default="results/ablation")
    args = ap.parse_args(argv)

    data_dir = _pick_data_dir(args.data_dir)
    base_cfg = load_yaml("configs/pinn.yaml")
    out_dir = project_root() / args.out
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for sc in args.scenarios:
        for seed in args.seeds:
            for variant in VARIANTS:
                row = run_one(sc, variant, seed, args, data_dir, base_cfg)
                rows.append(row)
                print(f"[{sc}] seed={seed} {variant:4s} | MAE ном {row['mae_nominal_C']:.2f} °C | "
                      f"по прогонам {row['mae_runs_mean_C']:.2f} ± {row['mae_runs_std_C']:.2f} | "
                      f"L2 {row['l2_rel_K'] * 100:.2f} % (dT: {row['l2_rel_dT'] * 100:.2f} %) | "
                      f"{row['seconds']:.0f} c", flush=True)
                pd.DataFrame(rows).to_csv(out_dir / "ablation_mlp_runs.csv", index=False)

    df = pd.DataFrame(rows)
    summ = (df.groupby(["scenario", "variant"])
              [["mae_nominal_C", "mae_runs_mean_C", "l2_rel_K", "l2_rel_dT"]]
              .agg(["mean", "std"]))
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.reset_index()
    summ.to_csv(out_dir / "ablation_mlp_summary.csv", index=False)

    for sc in args.scenarios:
        p = df[(df.scenario == sc) & (df.variant == "pinn")]["mae_nominal_C"].mean()
        m = df[(df.scenario == sc) & (df.variant == "mlp")]["mae_nominal_C"].mean()
        print(f"[{sc}] MAE номинал: PINN {p:.2f} °C | MLP {m:.2f} °C | отношение MLP/PINN = {m / p:.2f}")
    print(f"записано: {out_dir}")


if __name__ == "__main__":
    main()
