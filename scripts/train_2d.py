"""CLI: обучение 2D-PINN на зональном сценарии + оценка (MAE датчиков, поле L2, T(r,z))."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from qpinn.physics.config import load_scenarios, load_yaml, project_root
from qpinn.pinn.data2d import load_training_data_2d
from qpinn.pinn.train2d import evaluate_2d, field_l2, predict_numpy_2d, train_2d


def _pick_data_dir(d):
    if d is not None:
        return d
    for c in ("data/processed", "data/sample"):
        if (project_root() / c / "runs.parquet").exists():
            return c
    return None


def _save_field_plots(model, c, d, sc, out_dir):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        r, z = d["r_grid"], d["z_grid"]
        RR, ZZ = np.meshgrid(r, z, indexing="ij")
        times = [2.0, 10.0, 25.0]
        fig, axes = plt.subplots(2, len(times), figsize=(4 * len(times), 7))
        for j, tt in enumerate(times):
            Tp = predict_numpy_2d(model, RR.ravel(), ZZ.ravel(), np.full(RR.size, tt), c, "cpu").reshape(RR.shape) - 273.15
            Tf = d["T_interp"](np.column_stack([np.full(RR.size, tt), RR.ravel(), ZZ.ravel()])).reshape(RR.shape) - 273.15
            for i, (Z, ttl) in enumerate([(Tf, f"FEM t={tt}s"), (Tp, f"PINN t={tt}s")]):
                ax = axes[i, j]
                im = ax.pcolormesh(z * 1e3, r * 1e3, Z, shading="auto", cmap="inferno")
                ax.axvline(40.0, color="cyan", lw=1.0, ls="--")
                ax.set_title(ttl, fontsize=9)
                ax.set_xlabel("z, мм")
                ax.set_ylabel("r, мм")
                fig.colorbar(im, ax=ax)
        fig.suptitle(f"{sc}: T(r,z) PINN vs FEM (---- граница зон z=40 мм)")
        fig.tight_layout()
        fig.savefig(out_dir / f"{sc}_T_rz.png", dpi=110)
        plt.close(fig)
    except Exception as exc:  # noqa: BLE001
        print(f"(график не построен: {exc})")


def main(argv=None) -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="2D осесимметричная PINN (зональные сценарии)")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--all", action="store_true", help="все зональные сценарии")
    grp.add_argument("--scenario", default=None, help="зональный сценарий (zonal_water_40/60)")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args(argv)

    cfg = load_yaml("configs/pinn_2d.yaml")
    data_dir = _pick_data_dir(args.data_dir)
    if args.scenario:
        scenarios = [args.scenario]
    else:
        scenarios = [s.name for s in load_scenarios() if s.zonal]
    out_dir = project_root() / "results" / "2d"
    out_dir.mkdir(parents=True, exist_ok=True)

    for sc in scenarios:
        model, c, hist, info = train_2d(sc, epochs=args.epochs, lr=args.lr, data_dir=data_dir, config=cfg)
        print(f"[{sc}] loss {info['loss_first']:.4g} -> {info['loss_last']:.4g} | {info['seconds']:.0f} c | {info['checkpoint']}")
        d = load_training_data_2d(sc, data_dir)
        l2 = field_l2(model, c, d, "cpu")
        df, summ = evaluate_2d(model, c, sc, data_dir=data_dir)
        nom = float(df.loc[df["nominal"], "MAE_C"].iloc[0]) if df["nominal"].any() else float("nan")
        print(f"[{sc}] MAE номинал {nom:.2f} °C | mean по {summ['n']}: {summ['mean_C']:.2f}±{summ['std_C']:.2f} °C | field L2 {l2 * 100:.2f}%")
        df.to_csv(out_dir / f"{sc}_mae.csv", index=False)
        _save_field_plots(model, c, d, sc, out_dir)


if __name__ == "__main__":
    main()
