"""Тесты записи в TimescaleDB: чистые хелперы строк + опциональный интеграционный."""

from __future__ import annotations

from datetime import timezone

import numpy as np
import pandas as pd
import pytest

from qpinn.registry import timescale as ts


def test_db_enabled_env(monkeypatch) -> None:
    """Запись включена только при заданном DSN и не отключена флагом."""
    monkeypatch.delenv("QPINN_DB_DSN", raising=False)
    monkeypatch.delenv("QPINN_DB_WRITE", raising=False)
    assert ts.db_enabled() is False
    monkeypatch.setenv("QPINN_DB_DSN", "postgresql://x:y@localhost:5432/z")
    assert ts.db_enabled() is True
    monkeypatch.setenv("QPINN_DB_WRITE", "0")
    assert ts.db_enabled() is False


def test_measurement_rows_wide_to_long() -> None:
    """Широкий DataFrame датчиков -> строки measurement (ts, sensor_id, value)."""
    df = pd.DataFrame({"time_s": [0.0, 0.1, 0.2], "T_center_C": [900.0, 899.0, 898.0],
                       "T_mid_C": [880.0, 879.0, 878.0]})
    ids = {"T_center": 1, "T_mid": 2}
    rows = ts.measurement_rows("oil_20_run00", df, ids)
    assert len(rows) == 2 * 3
    assert rows[0][0] == "oil_20_run00" and rows[0][1] == 1
    assert rows[0][2].tzinfo == timezone.utc
    assert abs(rows[1][4] - 899.0) < 1e-9
    # ts растёт вместе с time_s
    assert rows[2][2] > rows[0][2]


def test_measurement_rows_missing_sensor() -> None:
    """Отсутствие датчика в sensor_ids -> KeyError (явная ошибка)."""
    df = pd.DataFrame({"time_s": [0.0], "T_unknown_C": [1.0]})
    with pytest.raises(KeyError):
        ts.measurement_rows("r", df, {"T_center": 1})


def test_prediction_rows_shape() -> None:
    """Строки прогнозов: по каждой точке на каждый датчик."""
    rows = ts.prediction_rows("r1", 5, {"T_center": 1, "T_mid": 2},
                              np.array([0.0, 0.1]), {"T_center": [900.0, 890.0],
                                                     "T_mid": [880.0, 870.0]})
    assert len(rows) == 4
    assert all(r[2] == 5 and r[0] == "r1" for r in rows)
    assert {r[1] for r in rows} == {1, 2}


def test_run_row_mapping() -> None:
    """Запись генератора/каталога корректно раскладывается в кортеж run."""
    rec = {"run_id": "oil_20_run00", "scenario": "oil_20", "medium": "oil_i20", "zonal": False,
           "bath_C": 40.0, "T0_C": 900.0, "transfer_s": 2.0, "htc_scale": 1.0,
           "noise_sigma_C": 1.0, "nominal": True, "sensor_path": "sensors/x.parquet",
           "field_path": "fields/x.zarr", "checksum": "abc",
           "generated_at": "2026-01-01T00:00:00+00:00"}
    row = ts.run_row(rec)
    assert len(row) == 14 and row[0] == "oil_20_run00" and row[13].tzinfo is not None


def _db_dsn():
    import os

    return os.environ.get("QPINN_DB_DSN")


@pytest.mark.skipif(not _db_dsn(), reason="нет QPINN_DB_DSN (TimescaleDB не запущена)")
def test_timescale_integration_upsert_sensor() -> None:
    """Интеграционно: схема применяется, датчик upsert-ится и читается из БД."""
    conn = ts.connect()
    try:
        ts.ensure_schema(conn)
        ids = ts.upsert_sensors(conn, "__pytest__", [{"name": "T_test", "r_m": 0.0, "z_m": 0.05}])
        assert "T_test" in ids
        fetched = ts.fetch_sensor_ids(conn, "__pytest__")
        assert fetched["T_test"] == ids["T_test"]
        with conn.cursor() as cur:
            cur.execute("DELETE FROM sensor WHERE scenario = %s", ("__pytest__",))
        conn.commit()
    finally:
        conn.close()
