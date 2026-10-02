"""Хранение данных прогонов: Parquet (датчики) и Zarr v3 (поля, blosc/zstd).

Поля хранятся в float32 с компрессией zstd; температура — в °C (данные),
доли фаз — безразмерные. Сетка (nodes, triangles) кладётся в каждый zarr
(самодостаточно для превью в браузере).
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def write_sensors_parquet(df: pd.DataFrame, path: str | Path) -> None:
    """Записать датчики в Parquet."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)


def read_sensors_parquet(path: str | Path) -> pd.DataFrame:
    """Прочитать датчики из Parquet."""
    return pd.read_parquet(path)


def write_fields_zarr(
    path: str | Path,
    time: np.ndarray,
    nodes: np.ndarray,
    triangles: np.ndarray,
    fields: dict[str, np.ndarray],
    clevel: int = 5,
) -> None:
    """Записать поля в Zarr v3: time, nodes, triangles и массивы fields (float32, zstd)."""
    import zarr
    import zarr.codecs as zc

    path = Path(path)
    if path.exists():
        shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    g = zarr.open_group(str(path), mode="w")
    comp = [zc.BloscCodec(cname="zstd", clevel=clevel)]
    g.create_array("time", data=np.asarray(time, dtype="float32"))
    g.create_array("nodes", data=np.asarray(nodes, dtype="float32"))
    g.create_array("triangles", data=np.asarray(triangles, dtype="int32"))
    for name, arr in fields.items():
        arr = np.asarray(arr, dtype="float32")
        a = g.create_array(name, shape=arr.shape, dtype="float32", chunks=arr.shape, compressors=comp)
        a[:] = arr


def read_fields_zarr(path: str | Path):
    """Открыть zarr-группу полей (режим read)."""
    import zarr

    return zarr.open_group(str(path), mode="r")
