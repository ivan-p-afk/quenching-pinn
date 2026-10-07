"""Каталог прогонов: манифест runs.parquet (+runs.csv), фильтры, загрузка, CLI.

Доступ к данным прогонов — только через каталог (правило проекта). Записи
содержат параметры прогона, пути к файлам, checksum, git hash, время генерации.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from ..physics.config import project_root
from ..contracts.checks import check_unique_run_ids


def resolve_data_dir(data_dir_: str | Path | None = None) -> Path:
    """Каталог данных (по умолчанию data/processed; относительный — от корня проекта)."""
    if data_dir_ is None:
        return project_root() / "data" / "processed"
    p = Path(data_dir_)
    return p if p.is_absolute() else project_root() / p


def manifest_path(data_dir_: str | Path | None = None) -> Path:
    """Путь к манифесту runs.parquet."""
    return resolve_data_dir(data_dir_) / "runs.parquet"


def load_manifest(data_dir_: str | Path | None = None) -> pd.DataFrame:
    """Загрузить манифест (пустой DataFrame, если ещё не сгенерирован)."""
    p = manifest_path(data_dir_)
    return pd.read_parquet(p) if p.exists() else pd.DataFrame()


def save_manifest(df: pd.DataFrame, data_dir_: str | Path | None = None) -> None:
    """Сохранить манифест в parquet и csv (для просмотра)."""
    check_unique_run_ids(df)
    p = manifest_path(data_dir_)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(p, index=False)
    df.to_csv(p.with_suffix(".csv"), index=False)


def filter_runs(df: pd.DataFrame, scenario=None, medium=None, run_id=None, nominal=None) -> pd.DataFrame:
    """Отфильтровать каталог по полям."""
    out = df
    if scenario is not None:
        out = out[out["scenario"] == scenario]
    if medium is not None:
        out = out[out["medium"] == medium]
    if run_id is not None:
        out = out[out["run_id"] == run_id]
    if nominal is not None:
        out = out[out["nominal"] == nominal]
    return out


def get_run(run_id: str, data_dir_: str | Path | None = None) -> dict | None:
    """Запись каталога для одного прогона (или None)."""
    df = load_manifest(data_dir_)
    row = df[df["run_id"] == run_id]
    return None if row.empty else row.iloc[0].to_dict()


def check_files(record: dict, data_dir_: str | Path | None = None) -> bool:
    """Проверить наличие файлов датчиков и полей прогона."""
    d = resolve_data_dir(data_dir_)
    return (d / record["sensor_path"]).exists() and (d / record["field_path"]).exists()


def load_sensors(run_id: str, data_dir_: str | Path | None = None) -> pd.DataFrame:
    """Загрузить датчики прогона (Parquet)."""
    rec = get_run(run_id, data_dir_)
    return pd.read_parquet(resolve_data_dir(data_dir_) / rec["sensor_path"])


def load_fields(run_id: str, data_dir_: str | Path | None = None):
    """Открыть поля прогона (Zarr-группа, режим read)."""
    import zarr

    rec = get_run(run_id, data_dir_)
    return zarr.open_group(str(resolve_data_dir(data_dir_) / rec["field_path"]), mode="r")


def main(argv=None) -> None:
    """CLI: python -m qpinn.registry list [--scenario <id>] [--run <run_id>]."""
    parser = argparse.ArgumentParser(prog="qpinn.registry", description="Каталог прогонов quenching-pinn")
    sub = parser.add_subparsers(dest="cmd")
    lp = sub.add_parser("list", help="список прогонов каталога")
    lp.add_argument("--scenario", default=None)
    lp.add_argument("--run", default=None)
    lp.add_argument("--data-dir", default=None)
    args = parser.parse_args(argv)
    if args.cmd != "list":
        parser.print_help()
        return
    df = filter_runs(load_manifest(args.data_dir), scenario=args.scenario, run_id=args.run)
    if df.empty:
        print("нет записей (сгенерируйте: python scripts/generate_data.py --all)")
        return
    cols = ["run_id", "scenario", "medium", "bath_C", "T0_C", "transfer_s", "htc_scale", "noise_sigma_C", "nominal"]
    print(df[cols].to_string(index=False))
