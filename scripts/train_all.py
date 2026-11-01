"""CLI: обучение PINN-суррогата --all (9 равномерных 1D + 2 зональных 2D) | --scenario.

Равномерные сценарии (oil/water/polymer) -> 1D-радиальная модель (train).
Зональные (zonal_water_40/60) -> 2D-осесимметричная (train_2d).
"""

from __future__ import annotations

import argparse
import sys

from qpinn.physics.config import load_scenarios, load_yaml, project_root
from qpinn.pinn.evaluate import evaluate_scenario
from qpinn.pinn.train import train


def _pick_data_dir(data_dir):
    """Каталог данных: аргумент, иначе data/processed, иначе data/sample."""
    if data_dir is not None:
        return data_dir
    for cand in ("data/processed", "data/sample"):
        if (project_root() / cand / "runs.parquet").exists():
            return cand
    return None


def _train_2d(sc, args, data_dir) -> None:
    """Обучить зональный сценарий 2D-моделью + L2."""
    from qpinn.pinn.data2d import load_training_data_2d
    from qpinn.pinn.train2d import field_l2, train_2d
    cfg = load_yaml("configs/pinn_2d.yaml")
    if args.epochs is not None:
        cfg = {**cfg, "training": {**cfg["training"], "epochs": args.epochs}}
    model, c, hist, info = train_2d(sc, epochs=args.epochs, lr=args.lr, data_dir=data_dir, config=cfg)
    d = load_training_data_2d(sc, data_dir)
    l2 = field_l2(model, c, d, "cpu")
    print(f"[{sc}] 2D loss {info['loss_first']:.4g} -> {info['loss_last']:.4g} | "
          f"L2 {l2 * 100:.2f}% | {info['seconds']:.0f} c | {info['checkpoint']}")


def main(argv=None) -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass

    ap = argparse.ArgumentParser(description="Обучение PINN-суррогата (1D равномерные + 2D зональные)")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--all", action="store_true", help="все 11 сценариев (9×1D + 2×2D)")
    grp.add_argument("--scenario", default=None, help="один сценарий (oil_20 ... zonal_water_40)")
    ap.add_argument("--epochs", type=int, default=None, help="эпох Adam (по умолчанию из configs/*.yaml)")
    ap.add_argument("--lr", type=float, default=None, help="начальный LR Adam")
    ap.add_argument("--data-dir", default=None, help="каталог данных (data/processed -> data/sample)")
    ap.add_argument("--no-eval", action="store_true", help="не считать MAE на датчиках (1D)")
    args = ap.parse_args(argv)

    cfg1d = load_yaml("configs/pinn.yaml")
    zonal = {s.name: s.zonal for s in load_scenarios()}
    if args.all:
        plan = [(s.name, s.zonal) for s in load_scenarios()]
    elif args.scenario:
        plan = [(args.scenario, zonal.get(args.scenario, False))]
    else:
        plan = [(cfg1d["data"]["scenario"], False)]
    data_dir = _pick_data_dir(args.data_dir)

    for sc, is_zonal in plan:
        if is_zonal:
            _train_2d(sc, args, data_dir)
            continue
        try:
            model, scfg, hist, info = train(sc, epochs=args.epochs, lr=args.lr,
                                            data_dir=data_dir, config=cfg1d)
        except (ValueError, NotImplementedError) as exc:
            print(f"[{sc}] пропуск: {exc}")
            continue
        print(f"[{sc}] loss {info['loss_first']:.4g} -> {info['loss_last']:.4g} | "
              f"{info['seconds']:.0f} c | {info['checkpoint']}")
        if not args.no_eval:
            try:
                df, summ = evaluate_scenario(model, scfg, sc, data_dir=data_dir)
            except FileNotFoundError as exc:
                print(f"[{sc}] оценка пропущена: {exc}")
                continue
            if "nominal" in df and df["nominal"].any():
                nom = float(df.loc[df["nominal"], "MAE_C"].iloc[0])
                print(f"[{sc}] MAE номинал (run00): {nom:.2f} °C | по {summ['n']} прогонам: "
                      f"{summ['mean_C']:.2f} ± {summ['std_C']:.2f} °C")
            else:
                print(f"[{sc}] MAE на датчиках: {summ['mean_C']:.2f} ± {summ['std_C']:.2f} °C "
                      f"(прогонов: {summ['n']})")


if __name__ == "__main__":
    main()
