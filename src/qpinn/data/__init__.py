"""Данные M3: DOE, имитатор АСУТП, хранение (Parquet/Zarr), генератор прогонов."""

from __future__ import annotations

from .acquisition import simulate_acquisition
from .doe import RunSpec, build_design
from .generator import generate_run
from .storage import (
    read_fields_zarr,
    read_sensors_parquet,
    write_fields_zarr,
    write_sensors_parquet,
)

__all__ = [
    "RunSpec",
    "build_design",
    "simulate_acquisition",
    "generate_run",
    "write_sensors_parquet",
    "read_sensors_parquet",
    "write_fields_zarr",
    "read_fields_zarr",
]
