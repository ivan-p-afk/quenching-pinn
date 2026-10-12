"""CLI: обучение PINN-суррогата (--all | --scenario) с параметрами --epochs/--lr."""

from __future__ import annotations

import argparse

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


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description="Обучение PINN-суррогата на данных FEM")
    grp = ap.add_mutually_exclusive_group()
    grp.add_argument("--all", action="store_true", help="обучить все сценарии")
    grp.add_argument("--scenario", default=None, help="один сценарий (например oil_20)")
    ap.add_argument("--epochs", type=int, default=None, help="эпох Adam (по умолчанию из configs/pinn.yaml)")
    ap.add_argument("--lr", type=float, default=None, help="начальный LR Adam")
    ap.add_argument("--data-dir", default=None, help="каталог данных (по умолчанию data/processed -> data/sample)")
    ap.add_argument("--no-eval", action="store_true", help="не считать MAE на датчиках")
    args = ap.parse_args(argv)

    cfg = load_yaml("configs/pinn.yaml")
    if args.all:
        scenarios = [sc.name for sc in load_scenarios()]
    elif args.scenario:
        scenarios = [args.scenario]
    else:
        scenarios = [cfg["data"]["scenario"]]
    data_dir = _pick_data_dir(args.data_dir)

    for sc in scenarios:
        model, scfg, hist, info = train(sc, epochs=args.epochs, lr=args.lr,
                                        data_dir=data_dir, config=cfg)
        print(f"[{sc}] loss {info['loss_first']:.4g} -> {info['loss_last']:.4g} | "
              f"{info['seconds']:.0f} c | {info['checkpoint']}")
        if not args.no_eval:
            try:
                df, summ = evaluate_scenario(model, scfg, sc, data_dir=data_dir)
                print(f"[{sc}] MAE на датчиках: {summ['mean_C']:.2f} ± {summ['std_C']:.2f} °C "
                      f"(прогонов: {summ['n']})")
            except FileNotFoundError as exc:
                print(f"[{sc}] оценка пропущена: {exc}")


if __name__ == "__main__":
    main()
