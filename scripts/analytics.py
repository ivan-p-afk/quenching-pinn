"""Аналитика временных рядов ЦД закалки в PostgreSQL + TimescaleDB.

Данные в БД наполняют:
- генератор (scripts/generate_data.py: run, sensor, measurement);
- обучение PINN (scripts/train_all.py: model_version, prediction).
Этот скрипт только читает уже заполненную БД и выполняет запросы: кривые
охлаждения, скорость |dT/dt|, сравнение с PINN, минутные агрегаты.
Подключение — --dsn или переменная окружения QPINN_DB_DSN.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

import pandas as pd

DEFAULT_DSN = "postgresql://postgres:postgres@localhost:5432/postgres"


def _safe(x) -> str:
    """Санитизация идентификатора для встраивания в SQL (демо)."""
    return x if re.fullmatch(r"[A-Za-z0-9_]+", str(x)) else ""


def _queries(exe, run_id: str, sensor_id: int) -> None:
    """Набор аналитических запросов через функцию exe(sql) -> DataFrame."""
    r, s = _safe(run_id), int(sensor_id)
    print("\n1) Кривая охлаждения (первые 5 отсчётов):")
    print(exe(f"SELECT time_s, value_c FROM measurement WHERE run_id='{r}' AND sensor_id={s} "
              f"ORDER BY ts LIMIT 5").to_string(index=False))
    print("\n2) Скорость охлаждения |dT/dt| (макс., центр):")
    print(exe(f"SELECT round(max(abs(dv))::numeric,2) AS max_rate_C_per_s FROM ("
              f"SELECT (value_c - LAG(value_c) OVER (ORDER BY ts)) / "
              f"nullif(time_s - LAG(time_s) OVER (ORDER BY ts),0) AS dv "
              f"FROM measurement WHERE run_id='{r}' AND sensor_id={s}) t").to_string(index=False))
    print("\n3) Сравнение с прогнозом PINN (MAE по центру):")
    print(exe(f"SELECT round((avg(abs(m.value_c - p.value_c)))::numeric,3) AS mae_C, count(*) AS n "
              f"FROM measurement m JOIN prediction p USING (run_id, sensor_id, time_s) "
              f"WHERE m.run_id='{r}' AND m.sensor_id={s}").to_string(index=False))
    print("\n4) Минутные агрегаты (downsampling) — первые 5:")
    print(exe(f"SELECT bucket, run_id, sensor_id, round(avg_c::numeric,2) AS avg_c, n "
              f"FROM measurement_1min WHERE run_id='{r}' AND sensor_id={s} "
              f"ORDER BY bucket LIMIT 5").to_string(index=False))


def _pick(conn, run_id: str | None, sensor_name: str):
    """Выбрать run_id и sensor_id из БД (по умолчанию — первый прогон, T_center)."""
    with conn.cursor() as cur:
        if run_id is None:
            cur.execute("SELECT run_id FROM run ORDER BY run_id LIMIT 1")
            row = cur.fetchone()
            if row is None:
                return None, None
            run_id = str(row[0])
        cur.execute("SELECT scenario FROM run WHERE run_id = %s", (run_id,))
        row = cur.fetchone()
        scenario = row[0] if row else None
        sid = None
        if scenario is not None:
            cur.execute("SELECT sensor_id FROM sensor WHERE scenario=%s AND name=%s",
                        (scenario, sensor_name))
            row = cur.fetchone()
            if row is None:
                cur.execute("SELECT sensor_id FROM sensor WHERE scenario=%s ORDER BY sensor_id LIMIT 1",
                            (scenario,))
                row = cur.fetchone()
            sid = int(row[0]) if row else None
    return run_id, sid


def main(argv=None) -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="Аналитика временных рядов (PostgreSQL + TimescaleDB)")
    ap.add_argument("--dsn", default=None, help="DSN подключения (по умолчанию из QPINN_DB_DSN)")
    ap.add_argument("--run", default=None, help="run_id (по умолчанию — первый в БД)")
    ap.add_argument("--sensor", default="T_center", help="имя датчика (по умолчанию T_center)")
    args = ap.parse_args(argv)

    try:
        import psycopg
    except ModuleNotFoundError:
        print("Нет psycopg. Установите зависимости: pip install -r requirements.txt")
        return

    dsn = args.dsn or os.environ.get("QPINN_DB_DSN") or DEFAULT_DSN
    try:
        conn = psycopg.connect(dsn, connect_timeout=5)
    except Exception as exc:  # noqa: BLE001
        print(f"Не удалось подключиться к TimescaleDB ({exc}).")
        print("Поднимите сервер и повторите: docker compose up -d timescaledb")
        return

    try:
        run_id, sensor_id = _pick(conn, args.run, args.sensor)
    except Exception as exc:  # noqa: BLE001
        conn.close()
        print(f"БД не готова ({exc}). Сначала сгенерируйте данные: "
              "python scripts/generate_data.py --all")
        return
    if run_id is None or sensor_id is None:
        conn.close()
        print("БД пуста: сгенерируйте данные (scripts/generate_data.py) — генератор пишет в БД.")
        return

    def exe(q: str) -> pd.DataFrame:
        with conn.cursor() as cur:
            cur.execute(q)
            cols = [c.name for c in cur.description]
            return pd.DataFrame(cur.fetchall(), columns=cols)

    print(f"TimescaleDB: run_id={run_id}, sensor_id={sensor_id}")
    _queries(exe, run_id, sensor_id)
    conn.close()


if __name__ == "__main__":
    main()
