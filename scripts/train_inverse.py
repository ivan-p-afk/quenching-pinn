"""CLI: идентификация HTC (обратная задача) по прогонам каталога.

  train_inverse.py --all                     # ночной: water_20/oil_20 (20), остальные 7 (5)
  train_inverse.py --scenario oil_20 --max-runs 2 --epochs 600

Результаты: results/inverse/inverse_runs.csv, inverse_summary.csv, boxplot_params.png.
Обучение — ТОЛЬКО по датчику в центре (r=0); T_mid (4 мм) — holdout.
"""

from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from qpinn.physics.config import load_scenarios, load_yaml, project_root
from qpinn.pinn.inverse import run_inverse
from qpinn.registry.catalog import get_run, load_manifest


def _pick_data_dir(data_dir):
    if data_dir is not None:
        return data_dir
    for cand in ("data/processed", "data/sample"):
        if (project_root() / cand / "runs.parquet").exists():
            return cand
    return None


def _n_runs(scenario: str, cfg: dict, override) -> int:
    if override is not None:
        return int(override)
    runs_cfg = cfg.get("runs", {})
    return int(runs_cfg.get(scenario, runs_cfg.get("default", 5)))


def main(argv=None) -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="Идентификация HTC (обратная задача)")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--all", action="store_true", help="все равномерные сценарии")
    grp.add_argument("--scenario", default=None, help="один сценарий (например oil_20)")
    ap.add_argument("--epochs", type=int, default=None, help="эпох Adam (по умолчанию из configs/inverse.yaml)")
    ap.add_argument("--max-runs", type=int, default=None, help="ограничить число прогонов на сценарий")
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args(argv)

    cfg = load_yaml("configs/inverse.yaml")
    if args.epochs is not None:
        cfg = {**cfg, "training": {**cfg["training"], "epochs": args.epochs}}
    data_dir = _pick_data_dir(args.data_dir)
    man = load_manifest(data_dir)
    if man is None or man.empty:
        print("нет данных (сгенерируйте: python scripts/generate_data.py --all)")
        return

    if args.scenario:
        plan = {args.scenario: _n_runs(args.scenario, cfg, args.max_runs)}
    else:
        all_sc = load_scenarios()
        uniform = [s.name for s in all_sc if not s.zonal]
        skipped = [s.name for s in all_sc if s.zonal]
        if skipped:
            print("пропуск зональных (1D-модель, нужна 2D): " + ", ".join(skipped))
        plan = {s: _n_runs(s, cfg, args.max_runs) for s in uniform}

    rows = []
    for sc, n in plan.items():
        run_ids = sorted(man[man["scenario"] == sc]["run_id"].tolist())[:n]
        for run_id in run_ids:
            try:
                out = run_inverse(run_id, data_dir=data_dir, config=cfg)
            except (ValueError, NotImplementedError) as exc:
                print(f"[{run_id}] пропуск: {exc}")
                continue
            rec = get_run(run_id, data_dir)
            row = {"run_id": run_id, "scenario": sc, "medium": rec["medium"],
                   "htc_scale": float(rec["htc_scale"]), "nominal": bool(rec["nominal"]),
                   "holdout_mae_C": out["holdout_mae_C"]}
            for k in out["true"]:
                row[f"true_{k}"] = out["true"][k]
                row[f"rec_{k}"] = out["recovered"][k]
                row[f"rel_{k}"] = (out["recovered"][k] - out["true"][k]) / out["true"][k]
            rows.append(row)
            print(f"[{run_id}] holdout MAE {out['holdout_mae_C']:.2f} °C | "
                  f"dT_peak rec/true {out['recovered']['nucleate.dT_peak']:.0f}/{out['true']['nucleate.dT_peak']:.0f} | "
                  f"h_peak rec/true {out['recovered']['nucleate.h_peak']:.0f}/{out['true']['nucleate.h_peak']:.0f}")

    df = pd.DataFrame(rows)
    out_dir = project_root() / "results" / "inverse"
    out_dir.mkdir(parents=True, exist_ok=True)
    if len(df) == 0:
        print("нет результатов")
        return
    df.to_csv(out_dir / "inverse_runs.csv", index=False)
    rel_cols = [c for c in df.columns if c.startswith("rel_")]
    df.groupby("scenario")[rel_cols + ["holdout_mae_C"]].agg(["mean", "std"]).to_csv(
        out_dir / "inverse_summary.csv")
    print("\nСредняя относительная ошибка параметров (mean±std, доли):\n"
          + df.groupby("scenario")[rel_cols].agg(["mean", "std"]).round(3).to_string())
    print(f"\nHoldout MAE по прогонам: {df['holdout_mae_C'].mean():.2f} ± {df['holdout_mae_C'].std(ddof=0):.2f} °C")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        names = [c[4:] for c in rel_cols]
        scenarios = list(df["scenario"].unique())
        fig, axes = plt.subplots(1, len(rel_cols), figsize=(3.2 * len(rel_cols), 4))
        axes = np.atleast_1d(axes)
        for ax, col, name in zip(axes, rel_cols, names):
            data = [df.loc[df["scenario"] == sc, col].dropna().values for sc in scenarios]
            ax.boxplot(data)
            ax.set_xticks(range(1, len(scenarios) + 1))
            ax.set_xticklabels(scenarios, rotation=90, fontsize=7)
            ax.axhline(0.0, color="k", lw=0.8)
            ax.axhspan(-0.3, 0.3, color="g", alpha=0.1)  # коридор ±30%
            ax.set_title(name, fontsize=9)
            ax.set_ylabel("отн. ошибка")
        fig.suptitle("Обратная задача: относительная ошибка параметров HTC (коридор ±30%)")
        fig.tight_layout()
        fig.savefig(out_dir / "boxplot_params.png", dpi=120)
        plt.close(fig)
        print(f"\nСохранено: {out_dir}")
    except Exception as exc:  # noqa: BLE001
        print(f"(график не построен: {exc})")


if __name__ == "__main__":
    main()
