"""CLI генерации синтетики quenching-pinn (M3).

Примеры:
  python scripts/generate_data.py --n-runs 2          # быстрый тест (2 прогона)
  python scripts/generate_data.py --scenario water_20 # все прогоны сценария
  python scripts/generate_data.py --run water_20_run00
  python scripts/generate_data.py --all               # все 220 (ночью)
Повторный запуск с тем же seed даёт идентичные файлы.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from qpinn.data.doe import build_design
from qpinn.data.generator import generate_run
from qpinn.physics.config import load_material, project_root
from qpinn.registry.catalog import load_manifest, save_manifest
from qpinn.contracts.checks import ContractViolation, check_checksums, check_files_exist, check_storage_budget


def main() -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="Генерация синтетических данных quenching-pinn")
    ap.add_argument("--all", action="store_true", help="все прогоны DOE")
    ap.add_argument("--scenario", default=None, help="только один сценарий")
    ap.add_argument("--run", default=None, help="только один run_id")
    ap.add_argument("--n-runs", dest="n_runs", type=int, default=None, help="ограничить число прогонов")
    ap.add_argument("--duration", type=float, default=None, help="длительность расчёта, с")
    ap.add_argument("--seed", type=int, default=None, help="seed плана DOE")
    ap.add_argument("--data-dir", default="data/processed", help="каталог данных")
    args = ap.parse_args()

    runs, doe = build_design(seed=args.seed)
    if args.duration is not None:
        doe["design"]["duration_s"] = args.duration

    if args.run is not None:
        sel = [r for r in runs if r.run_id == args.run]
    elif args.scenario is not None:
        sel = [r for r in runs if r.scenario == args.scenario]
    else:
        sel = runs
    if args.n_runs is not None:
        sel = sel[:args.n_runs]
    elif args.run is None and args.scenario is None and not args.all:
        sel = sel[:1]
    if not sel:
        print("нечего генерировать (проверьте --scenario/--run)")
        return

    out = project_root() / args.data_dir
    material = load_material()
    try:
        from qpinn.registry import timescale
        if timescale.db_enabled():
            timescale.init_db()
    except Exception as exc:  # noqa: BLE001
        print(f"БД: предупреждение — инициализация пропущена ({exc})")
    manifest = load_manifest(str(out))
    records = []
    for i, run in enumerate(sel, 1):
        try:
            rec = generate_run(run, doe, out, material=material)
        except ContractViolation as exc:
            print(f"[{i}/{len(sel)}] {run.run_id}: пропуск ({exc})")
            continue
        records.append(rec)
        print(f"[{i}/{len(sel)}] {run.run_id}: OK (checksum {rec['checksum'][:10]})")

    new_df = pd.DataFrame(records)
    if manifest.empty:
        combined = new_df
    else:
        combined = pd.concat([manifest[~manifest["run_id"].isin(new_df["run_id"])], new_df], ignore_index=True)
    save_manifest(combined, str(out))
    check_files_exist(combined, out)
    check_checksums(combined, out)
    check_storage_budget(out)
    try:
        from qpinn.registry import timescale
        if timescale.db_enabled():
            timescale.refresh_aggregates()
    except Exception as exc:  # noqa: BLE001
        print(f"БД: предупреждение — агрегаты не обновлены ({exc})")
    print(f"готово: {len(records)} прогонов; манифест: {out / 'runs.parquet'}")


if __name__ == "__main__":
    main()
