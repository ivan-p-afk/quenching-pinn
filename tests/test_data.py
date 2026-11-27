"""Тесты M3: DOE, имитатор АСУТП, хранение, каталог, детерминизм."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd

from qpinn.data.acquisition import simulate_acquisition
from qpinn.data.doe import build_design
from qpinn.data.storage import read_sensors_parquet, write_sensors_parquet


def test_doe_count_and_nominal() -> None:
    """DOE: 220 прогонов, 11 номинальных, 11 сценариев; run00 — номинал."""
    runs, _doe = build_design()
    assert len(runs) == 220
    assert sum(r.nominal for r in runs) == 11
    assert len(set(r.scenario for r in runs)) == 11
    for r in runs:
        assert r.run_id.endswith("_run00") == r.nominal
        if r.nominal:
            assert abs(r.transfer_s - 2.0) < 1e-6 and abs(r.T0_C - 900.0) < 1e-6


def test_doe_deterministic() -> None:
    """Один seed -> одинаковый DOE."""
    a, _ = build_design(seed=42)
    b, _ = build_design(seed=42)
    assert [r.run_id for r in a] == [r.run_id for r in b]
    assert [r.htc_scale for r in a] == [r.htc_scale for r in b]


def test_run_id_format() -> None:
    """Формат run_id: <scenario>_runNN."""
    runs, _ = build_design()
    assert runs[0].run_id == "oil_20_run00"
    assert runs[-1].run_id.endswith("_run19")


def test_acquisition_no_long_gaps() -> None:
    """Пропуски не длиннее 2 подряд; NaN нет после интерполяции."""
    t = np.linspace(0.0, 60.0, 601)
    vals = np.vstack([900.0 - 100.0 * t / np.sqrt(1.0 + (t / 5.0) ** 2),
                      900.0 - 80.0 * t / np.sqrt(1.0 + (t / 6.0) ** 2)])
    measured, gap = simulate_acquisition(t, vals, sigma_C=1.0, seed=1)
    assert measured.shape == vals.shape
    assert not np.isnan(measured).any()
    for k in range(gap.shape[0]):
        run = 0
        for g in gap[k]:
            run = run + 1 if g else 0
            assert run <= 2


def test_storage_parquet_roundtrip(tmp_path) -> None:
    """Parquet: запись/чтение датчиков."""
    df = pd.DataFrame({"time_s": np.arange(5.0), "T_center_C": np.arange(5.0) + 900.0})
    p = tmp_path / "s.parquet"
    write_sensors_parquet(df, p)
    back = read_sensors_parquet(p)
    assert list(back.columns) == list(df.columns) and len(back) == 5


def test_storage_zarr_roundtrip(tmp_path) -> None:
    """Zarr v3: запись/чтение полей."""
    from qpinn.data.storage import read_fields_zarr, write_fields_zarr

    nodes = np.random.rand(2, 6).astype("float32")
    tri = np.array([[0, 1, 2], [1, 2, 3]]).T
    fields = {"T": np.random.rand(4, 6).astype("float32"), "pearlite": np.zeros((4, 6), "float32")}
    p = tmp_path / "f.zarr"
    write_fields_zarr(p, np.arange(4.0), nodes, tri, fields)
    g = read_fields_zarr(p)
    assert g["T"].shape == (4, 6) and g["nodes"].shape == (2, 6)


def test_generate_run_deterministic(tmp_path) -> None:
    """Повторная генерация прогона -> одинаковый checksum (детерминизм)."""
    from qpinn.data.generator import generate_run
    from qpinn.physics.config import load_material

    runs, doe = build_design(seed=7)
    doe2 = copy.deepcopy(doe)
    doe2["design"]["duration_s"] = 60.0
    doe2["design"]["mesh"] = {"nr": 6, "nz": 12}
    mat = load_material()
    r = runs[1]
    rec1 = generate_run(r, doe2, tmp_path / "a", material=mat, field_hz_override=1.0, db_write=False)
    rec2 = generate_run(r, doe2, tmp_path / "b", material=mat, field_hz_override=1.0, db_write=False)
    assert rec1["checksum"] == rec2["checksum"]
    assert (tmp_path / "a" / rec1["sensor_path"]).exists()
    assert (tmp_path / "a" / rec1["field_path"]).exists()


def test_catalog(tmp_path) -> None:
    """Каталог: сохранение/загрузка/фильтры/get_run."""
    from qpinn.registry.catalog import filter_runs, get_run, load_manifest, save_manifest

    df = pd.DataFrame({"run_id": ["a_run00", "a_run01", "b_run00"],
                       "scenario": ["a", "a", "b"], "medium": ["water"] * 3,
                       "nominal": [True, False, True]})
    save_manifest(df, tmp_path)
    man = load_manifest(tmp_path)
    assert len(man) == 3
    assert len(filter_runs(man, scenario="a")) == 2
    assert get_run("a_run01", tmp_path)["scenario"] == "a"
    assert (tmp_path / "runs.csv").exists()
