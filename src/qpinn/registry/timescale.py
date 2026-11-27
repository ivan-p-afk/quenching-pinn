"""Запись данных ЦД закалки в PostgreSQL + TimescaleDB (приёмник для аналитики).

Чтение каталога/обучение PINN остаются файловыми (registry/catalog.py) — этот
модуль только добавляет запись в БД поверх файлов. Включение — по наличию
QPINN_DB_DSN (Docker Compose задаёт его контейнеру jupyter); отключить можно
переменной QPINN_DB_WRITE=0. Ошибки БД не ломают генерацию: вызывающий код
ловит исключения и пишет предупреждение.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

from ..physics.config import project_root

TS_BASE = datetime(2026, 1, 1, tzinfo=timezone.utc)
_ENSURED_DSN: str | None = None
_RUN_COLS_SQL = ("run_id, scenario, medium, zonal, bath_c, t0_c, transfer_s, htc_scale, "
                 "noise_sigma_c, nominal, sensor_path, field_path, checksum, generated_at")
_RUN_UPDATE = ("scenario = EXCLUDED.scenario, medium = EXCLUDED.medium, zonal = EXCLUDED.zonal, "
               "bath_c = EXCLUDED.bath_c, t0_c = EXCLUDED.t0_c, transfer_s = EXCLUDED.transfer_s, "
               "htc_scale = EXCLUDED.htc_scale, noise_sigma_c = EXCLUDED.noise_sigma_c, "
               "nominal = EXCLUDED.nominal, sensor_path = EXCLUDED.sensor_path, "
               "field_path = EXCLUDED.field_path, checksum = EXCLUDED.checksum, "
               "generated_at = EXCLUDED.generated_at")


def dsn(default: str | None = None) -> str | None:
    """DSN из QPINN_DB_DSN (или значение по умолчанию)."""
    return os.environ.get("QPINN_DB_DSN") or default


def db_enabled() -> bool:
    """Запись в БД включена: задан DSN и QPINN_DB_WRITE не отключён."""
    if not dsn():
        return False
    return os.environ.get("QPINN_DB_WRITE", "1").strip().lower() not in {"0", "false", "no", "off"}


def connect(conn_dsn: str | None = None):
    """Открыть соединение psycopg к TimescaleDB."""
    import psycopg

    return psycopg.connect(conn_dsn or dsn(), connect_timeout=5)


def schema_sql() -> str:
    """Текст DDL-схемы db/schema.sql."""
    return (project_root() / "db" / "schema.sql").read_text(encoding="utf-8")


def ensure_schema(conn) -> None:
    """Применить db/schema.sql (идемпотентно, IF NOT EXISTS)."""
    with conn.cursor() as cur:
        cur.execute(schema_sql())
    conn.commit()


def _ensure_schema_once(conn) -> None:
    """Применить схему один раз на DSN в рамках процесса."""
    global _ENSURED_DSN
    key = conn.info.dsn
    if _ENSURED_DSN == key:
        return
    ensure_schema(conn)
    _ENSURED_DSN = key


def _sensor_triplets(sensors: Iterable) -> Iterable[tuple[str, float, float]]:
    """Имена и координаты датчиков из списка dict или Sensor."""
    for s in sensors:
        if isinstance(s, dict):
            yield str(s["name"]), float(s["r_m"]), float(s["z_m"])
        else:
            yield str(s.name), float(s.r_m), float(s.z_m)


def _to_dt(value: Any) -> datetime | None:
    """Привести generated_at к timezone-aware datetime."""
    if value is None:
        return None
    if hasattr(value, "to_pydatetime"):
        value = value.to_pydatetime()
    if isinstance(value, str):
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if isinstance(value, datetime) and value.tzinfo is None:
        value = value.replace(tzinfo=timezone.utc)
    return value


def run_row(rec: dict) -> tuple:
    """Кортеж значений для таблицы run из записи каталога/генератора."""
    return (rec["run_id"], rec["scenario"], rec["medium"], bool(rec.get("zonal", False)),
            float(rec["bath_C"]), float(rec["T0_C"]), float(rec["transfer_s"]),
            float(rec["htc_scale"]), float(rec["noise_sigma_C"]), bool(rec["nominal"]),
            rec["sensor_path"], rec["field_path"], rec.get("checksum"),
            _to_dt(rec.get("generated_at")))


def upsert_run(conn, rec: dict) -> None:
    """Записать/обновить запись прогона в таблице run."""
    with conn.cursor() as cur:
        cur.execute(
            f"INSERT INTO run ({_RUN_COLS_SQL}) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) "
            f"ON CONFLICT (run_id) DO UPDATE SET {_RUN_UPDATE}", run_row(rec))


def upsert_sensors(conn, scenario: str, sensors: Iterable) -> dict[str, int]:
    """Записать датчики сценария (UNIQUE scenario,name) -> {name: sensor_id}."""
    ids: dict[str, int] = {}
    with conn.cursor() as cur:
        for name, r_m, z_m in _sensor_triplets(sensors):
            cur.execute(
                "INSERT INTO sensor (scenario, name, r_m, z_m) VALUES (%s, %s, %s, %s) "
                "ON CONFLICT (scenario, name) DO UPDATE SET r_m = EXCLUDED.r_m, z_m = EXCLUDED.z_m "
                "RETURNING sensor_id", (scenario, name, r_m, z_m))
            ids[name] = int(cur.fetchone()[0])
    return ids


def fetch_sensor_ids(conn, scenario: str) -> dict[str, int]:
    """Прочитать {name: sensor_id} для сценария."""
    with conn.cursor() as cur:
        cur.execute("SELECT name, sensor_id FROM sensor WHERE scenario = %s", (scenario,))
        return {str(n): int(i) for n, i in cur.fetchall()}


def upsert_runs_from_manifest(conn, manifest, scenario: str | None = None) -> int:
    """Записать в run записи манифеста (все или одного сценария)."""
    if manifest is None or len(manifest) == 0:
        return 0
    df = manifest if scenario is None else manifest[manifest["scenario"] == scenario]
    n = 0
    for rec in df.to_dict("records"):
        upsert_run(conn, rec)
        n += 1
    return n


def measurement_rows(run_id: str, sensor_df, sensor_ids: dict[str, int]) -> list[tuple]:
    """Широкий DataFrame датчиков -> строки (run_id, sensor_id, ts, time_s, value_c)."""
    st = sensor_df["time_s"].values.astype(float)
    times = [TS_BASE + timedelta(seconds=float(v)) for v in st]
    cols = [c for c in sensor_df.columns if c != "time_s"]
    rows: list[tuple] = []
    for col in cols:
        name = col[:-2] if col.endswith("_C") else col
        if name not in sensor_ids:
            raise KeyError(f"датчик {name!r} не найден в таблице sensor")
        sid = int(sensor_ids[name])
        vals = sensor_df[col].values.astype(float)
        for i in range(len(st)):
            rows.append((run_id, sid, times[i], float(st[i]), float(vals[i])))
    return rows


def replace_measurement(conn, run_id: str, sensor_df, sensor_ids: dict[str, int]) -> int:
    """Заменить измерения прогона (DELETE + COPY) — идемпотентно при пересчёте."""
    rows = measurement_rows(run_id, sensor_df, sensor_ids)
    with conn.cursor() as cur:
        cur.execute("DELETE FROM measurement WHERE run_id = %s", (run_id,))
        with cur.copy("COPY measurement (run_id, sensor_id, ts, time_s, value_c) FROM STDIN") as cp:
            for row in rows:
                cp.write_row(row)
    return len(rows)


def prediction_rows(run_id: str, model_version_id: int, sensor_ids: dict[str, int],
                    time_s, values_by_name: dict[str, Any]) -> list[tuple]:
    """Строки прогнозов (run_id, sensor_id, model_version_id, ts, time_s, value_c)."""
    st = [float(v) for v in time_s]
    times = [TS_BASE + timedelta(seconds=v) for v in st]
    rows: list[tuple] = []
    for name, vals in values_by_name.items():
        sid = int(sensor_ids[name])
        arr = [float(v) for v in vals]
        for i, tv in enumerate(st):
            rows.append((run_id, sid, int(model_version_id), times[i], tv, arr[i]))
    return rows


def replace_prediction(conn, model_version_id: int, run_id: str, rows: list[tuple]) -> int:
    """Заменить прогнозы PINN для (model_version_id, run_id)."""
    with conn.cursor() as cur:
        cur.execute("DELETE FROM prediction WHERE model_version_id = %s AND run_id = %s",
                    (int(model_version_id), run_id))
        if rows:
            with cur.copy("COPY prediction (run_id, sensor_id, model_version_id, ts, time_s, value_c) "
                          "FROM STDIN") as cp:
                for row in rows:
                    cp.write_row(row)
    return len(rows)


def upsert_model_version(conn, scenario: str, kind: str, checkpoint: str, dim: int,
                         mae_c: float | None = None, field_l2: float | None = None,
                         metrics: dict | None = None) -> int:
    """Записать/обновить версию модели -> model_version_id."""
    metrics_json = json.dumps(metrics, ensure_ascii=False) if metrics is not None else None
    with conn.cursor() as cur:
        cur.execute(
            "SELECT model_version_id FROM model_version WHERE scenario=%s AND kind=%s AND checkpoint=%s "
            "ORDER BY model_version_id LIMIT 1", (scenario, kind, checkpoint))
        row = cur.fetchone()
        if row is not None:
            mid = int(row[0])
            cur.execute(
                "UPDATE model_version SET dim=%s, mae_c=%s, field_l2=%s, metrics_json=%s::jsonb, "
                "trained_at=now() WHERE model_version_id=%s",
                (int(dim), mae_c, field_l2, metrics_json, mid))
            return mid
        cur.execute(
            "INSERT INTO model_version (scenario, kind, checkpoint, dim, mae_c, field_l2, metrics_json) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s::jsonb) RETURNING model_version_id",
            (scenario, kind, checkpoint, int(dim), mae_c, field_l2, metrics_json))
        return int(cur.fetchone()[0])


def _htc_fields(params) -> tuple:
    """Поля HTCParams для таблицы htc_curve."""
    return (float(params.film.h), float(params.transition.dT_mid), float(params.transition.width),
            float(params.nucleate.h_peak), float(params.nucleate.dT_peak),
            float(params.nucleate.width), float(params.convection.coef),
            float(params.convection.eps))


def _upsert_htc_curve(conn, name: str, params) -> int:
    """Записать/обновить HTC-кривую по имени -> htc_curve_id."""
    with conn.cursor() as cur:
        cur.execute(
            "INSERT INTO htc_curve (name, film_h, transition_dt_mid, transition_width, "
            "nucleate_h_peak, nucleate_dT_peak, nucleate_width, convection_coef, convection_eps) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s) "
            "ON CONFLICT (name) DO UPDATE SET film_h=EXCLUDED.film_h, "
            "transition_dt_mid=EXCLUDED.transition_dt_mid, transition_width=EXCLUDED.transition_width, "
            "nucleate_h_peak=EXCLUDED.nucleate_h_peak, nucleate_dT_peak=EXCLUDED.nucleate_dT_peak, "
            "nucleate_width=EXCLUDED.nucleate_width, convection_coef=EXCLUDED.convection_coef, "
            "convection_eps=EXCLUDED.convection_eps RETURNING htc_curve_id",
            (name, *_htc_fields(params)))
        return int(cur.fetchone()[0])


def sync_reference_data(conn) -> None:
    """Справочники: HTC-кривые сред (htc.yaml) и зоны кипения (boiling_zones.yaml)."""
    from ..physics.boiling_zones import load_boiling_zones
    from ..physics.config import load_htc

    for key, params in load_htc().items():
        _upsert_htc_curve(conn, f"media:{key}", params)
    for zone in load_boiling_zones():
        curve_id = _upsert_htc_curve(conn, f"zone:{zone.name}", zone.params)
        with conn.cursor() as cur:
            cur.execute("DELETE FROM boiling_zone WHERE name = %s", (zone.name,))
            cur.execute(
                "INSERT INTO boiling_zone (name, label, z_min_m, z_max_m, htc_curve_id) "
                "VALUES (%s,%s,%s,%s,%s)",
                (zone.name, zone.label, float(zone.z_min), float(zone.z_max), curve_id))


def write_generated_run(rec: dict, sensor_df, sensors: Iterable) -> int:
    """Записать прогон (run, sensor, measurement) — одна транзакция на прогон."""
    conn = connect()
    try:
        _ensure_schema_once(conn)
        sensor_ids = upsert_sensors(conn, rec["scenario"], sensors)
        upsert_run(conn, rec)
        n = replace_measurement(conn, rec["run_id"], sensor_df, sensor_ids)
        conn.commit()
        return n
    finally:
        conn.close()


def init_db(conn_dsn: str | None = None) -> None:
    """Создать схему и наполнить справочники (идемпотентно)."""
    global _ENSURED_DSN
    conn = connect(conn_dsn)
    try:
        ensure_schema(conn)
        sync_reference_data(conn)
        conn.commit()
        _ENSURED_DSN = conn.info.dsn
    finally:
        conn.close()


def refresh_aggregates(conn_dsn: str | None = None) -> None:
    """Материализовать непрерывный агрегат measurement_1min по всем данным."""
    conn = connect(conn_dsn)
    try:
        conn.autocommit = True
        with conn.cursor() as cur:
            cur.execute("CALL refresh_continuous_aggregate('measurement_1min', NULL, NULL)")
    finally:
        conn.close()
