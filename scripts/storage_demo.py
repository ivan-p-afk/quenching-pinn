"""Демо хранилища временных рядов ЦД закалки.

По умолчанию — DuckDB (без внешних сервисов): создаёт БД, грузит runs.parquet и датчики
из Parquet, прогноз PINN, выполняет запросы (кривые охлаждения, скорость, сравнение с
PINN, downsampling).

--timescale — PostgreSQL+TimescaleDB по DSN из переменной окружения QPINN_DB_DSN:
применяет db/schema.sql, грузит те же данные, те же запросы. При недоступном сервере —
понятное сообщение с инструкцией (Docker-команда — в docs/ts_storage_design.md).
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from qpinn.physics.config import load_scenarios, project_root
from qpinn.registry.catalog import load_manifest, load_sensors

BASE = datetime(2026, 1, 1, 0, 0, 0)
RUN_COLS = ["run_id", "scenario", "medium", "zonal", "bath_c", "t0_c", "transfer_s",
            "htc_scale", "noise_sigma_c", "nominal", "sensor_path", "field_path",
            "checksum", "generated_at"]


def _pick_data_dir(d):
    if d is not None:
        return d
    for c in ("data/processed", "data/sample"):
        if (project_root() / c / "runs.parquet").exists():
            return c
    return None


def _scen_sensors():
    return {sc.name: [(s.name, s.r_m, s.z_m) for s in sc.sensors] for sc in load_scenarios()}


def _safe(x):
    """Санитизация идентификатора для встраивания в SQL (демо)."""
    return x if re.fullmatch(r"[A-Za-z0-9_]+", str(x)) else ""


def _build(man, data_dir):
    """Собрать DataFrame-ы: run, sensor, measurement, prediction, model_version."""
    runs = man.rename(columns={"bath_C": "bath_c", "T0_C": "t0_c", "noise_sigma_C": "noise_sigma_c"})
    runs["generated_at"] = pd.to_datetime(runs["generated_at"], errors="coerce")
    runs = runs[RUN_COLS].copy()

    ss = _scen_sensors()
    scenarios = sorted(man["scenario"].unique())
    srows, smap, sid = [], {}, 0
    for sc in scenarios:
        for (name, r, z) in ss[sc]:
            srows.append(dict(sensor_id=sid, scenario=sc, name=name, r_m=r, z_m=z))
            smap[(sc, name)] = sid
            sid += 1
    sensors = pd.DataFrame(srows)

    frames = []
    for _, rec in man.iterrows():
        sc, run = rec["scenario"], rec["run_id"]
        s = load_sensors(run, data_dir)
        st = s["time_s"].values.astype(float)
        ts = [BASE + timedelta(seconds=float(v)) for v in st]
        cols = [c for c in s.columns if c != "time_s"]
        for k, col in enumerate(cols):
            frames.append(pd.DataFrame({"run_id": run, "sensor_id": smap[(sc, cols[k][:-2])],
                                        "ts": ts, "time_s": st,
                                        "value_c": s[col].values.astype(float)}))
    measurement = pd.concat(frames, ignore_index=True)

    preds, mvs = [], []
    model_scen = "oil_20"
    ck = project_root() / "checkpoints" / f"pinn_{model_scen}.pt"
    if ck.exists():
        from qpinn.pinn.evaluate import predict_numpy
        from qpinn.pinn.train import load_model
        model, cfg = load_model(model_scen, str(project_root() / "checkpoints"))
        mvs.append(dict(model_version_id=1, scenario=model_scen, kind="1D",
                        checkpoint=str(ck.name), dim=2, mae_c=None, field_l2=None,
                        metrics_json=None, trained_at=BASE))
        for run in man[man["scenario"] == model_scen]["run_id"]:
            s = load_sensors(run, data_dir)
            st = s["time_s"].values.astype(float)
            ts = [BASE + timedelta(seconds=float(v)) for v in st]
            for (name, r, z) in ss[model_scen]:
                Tp = predict_numpy(model, np.full(st.size, r), st, cfg, "cpu") - 273.15
                preds.append(pd.DataFrame({"run_id": run, "sensor_id": smap[(model_scen, name)],
                                           "model_version_id": 1, "ts": ts, "time_s": st, "value_c": Tp}))
    prediction = pd.concat(preds, ignore_index=True) if preds else pd.DataFrame(
        columns=["run_id", "sensor_id", "model_version_id", "ts", "time_s", "value_c"])
    model_version = pd.DataFrame(mvs)
    return runs, sensors, measurement, prediction, model_version


def _queries(exe, run_id, sensor_id):
    """Набор демо-запросов через функцию exe(sql) -> DataFrame."""
    r, s = _safe(run_id), int(sensor_id)
    print("\n1) Кривая охлаждения (первые 5 отсчётов):")
    print(exe(f"SELECT time_s, value_c FROM measurement WHERE run_id='{r}' AND sensor_id={s} "
              f"ORDER BY ts LIMIT 5").to_string(index=False))
    print("\n2) Скорость охлаждения |dT/dt| (макс., центр):")
    print(exe(f"SELECT round(max(abs(dv)),2) AS max_rate_C_per_s FROM ("
              f"SELECT (value_c - LAG(value_c) OVER (ORDER BY ts)) / "
              f"nullif(time_s - LAG(time_s) OVER (ORDER BY ts),0) AS dv "
              f"FROM measurement WHERE run_id='{r}' AND sensor_id={s}) t").to_string(index=False))
    print("\n3) Сравнение с прогнозом PINN (MAE по центру):")
    print(exe(f"SELECT round(avg(abs(m.value_c - p.value_c)),3) AS mae_C, count(*) AS n "
              f"FROM measurement m JOIN prediction p USING (run_id, sensor_id, time_s) "
              f"WHERE m.run_id='{r}' AND m.sensor_id={s}").to_string(index=False))
    print("\n4) Минутные агрегаты (downsampling) — первые 5:")
    print(exe(f"SELECT bucket, run_id, sensor_id, round(avg_c,2) AS avg_c, n "
              f"FROM measurement_1min WHERE run_id='{r}' AND sensor_id={s} "
              f"ORDER BY bucket LIMIT 5").to_string(index=False))


def run_duckdb(data_dir, db_path):
    import duckdb

    if db_path.exists():
        db_path.unlink()
    runs, sensors, meas, pred, mv = _build(load_manifest(data_dir), data_dir)
    con = duckdb.connect(str(db_path))
    con.execute((project_root() / "db/schema_duckdb.sql").read_text(encoding="utf-8"))
    con.register("runs_df", runs); con.execute("INSERT INTO run BY NAME SELECT * FROM runs_df")
    con.register("sensors_df", sensors); con.execute("INSERT INTO sensor BY NAME SELECT * FROM sensors_df")
    con.register("mv_df", mv); con.execute("INSERT INTO model_version BY NAME SELECT * FROM mv_df")
    con.register("meas_df", meas); con.execute("INSERT INTO measurement BY NAME SELECT * FROM meas_df")
    con.register("pred_df", pred); con.execute("INSERT INTO prediction BY NAME SELECT * FROM pred_df")
    print(f"DuckDB: загружено прогонов={len(runs)}, датчиков={len(sensors)}, "
          f"измерений={len(meas)}, прогнозов={len(pred)} -> {db_path}")
    run_id = runs.iloc[0]["run_id"]
    sid = int(sensors[(sensors.scenario == runs.iloc[0]["scenario"]) & (sensors.name == "T_center")]["sensor_id"].iloc[0])
    _queries(lambda q: con.execute(q).df(), run_id, sid)
    con.close()


def run_timescale(data_dir, dsn):
    try:
        import psycopg
    except ModuleNotFoundError:
        print("Нет psycopg. Установи: pip install -r requirements-db.txt")
        return
    try:
        conn = psycopg.connect(dsn, connect_timeout=5)
    except Exception as exc:  # noqa: BLE001
        print(f"Не удалось подключиться к TimescaleDB ({exc}).")
        print("Подними сервер и повтори:")
        print("  docker run -d --name qpinn-ts -p 5432:5432 -e POSTGRES_PASSWORD=postgres timescale/timescaledb-ha:pg16")
        print("  export QPINN_DB_DSN='postgresql://postgres:postgres@localhost:5432/postgres'")
        print("Подробнее — docs/ts_storage_design.md.")
        return
    runs, sensors, meas, pred, mv = _build(load_manifest(data_dir), data_dir)
    with conn.cursor() as cur:
        cur.execute((project_root() / "db/schema.sql").read_text(encoding="utf-8"))
        for tbl, df in [("run", runs), ("sensor", sensors), ("model_version", mv),
                        ("measurement", meas), ("prediction", pred)]:
            if len(df) == 0:
                continue
            d = df.copy()
            if "ts" in d:
                d["ts"] = pd.to_datetime(d["ts"]).dt.tz_localize("UTC")
            cols = list(d.columns)
            with cur.copy(f"COPY {tbl} ({', '.join(cols)}) FROM STDIN") as cp:
                for row in d.itertuples(index=False, name=None):
                    cp.write_row(row)
        conn.commit()
    print(f"TimescaleDB: загружено прогонов={len(runs)}, измерений={len(meas)}, прогнозов={len(pred)}")
    run_id = runs.iloc[0]["run_id"]
    sid = int(sensors[(sensors.scenario == runs.iloc[0]["scenario"]) & (sensors.name == "T_center")]["sensor_id"].iloc[0])

    def exe(q):
        with conn.cursor() as cur:
            cur.execute(q)
            cols = [c.name for c in cur.description]
            return pd.DataFrame(cur.fetchall(), columns=cols)

    _queries(exe, run_id, sid)
    conn.close()


def main(argv=None) -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8")
        except Exception:  # noqa: BLE001
            pass
    ap = argparse.ArgumentParser(description="Демо хранилища временных рядов (DuckDB / TimescaleDB)")
    ap.add_argument("--timescale", action="store_true", help="режим PostgreSQL+TimescaleDB (DSN из QPINN_DB_DSN)")
    ap.add_argument("--dsn", default=None, help="DSN (по умолчанию из QPINN_DB_DSN)")
    ap.add_argument("--data-dir", default=None)
    ap.add_argument("--db", default=None, help="путь к DuckDB-файлу (по умолчанию results/storage_demo.duckdb)")
    args = ap.parse_args(argv)

    data_dir = _pick_data_dir(args.data_dir)
    if data_dir is None:
        print("нет данных (сгенерируйте: python scripts/generate_data.py --all)")
        return

    if args.timescale:
        dsn = args.dsn or os.environ.get("QPINN_DB_DSN")
        if not dsn:
            print("Не задана QPINN_DB_DSN.")
            print("  export QPINN_DB_DSN='postgresql://postgres:postgres@localhost:5432/postgres'")
            print("  docker run -d --name qpinn-ts -p 5432:5432 -e POSTGRES_PASSWORD=postgres timescale/timescaledb-ha:pg16")
            return
        run_timescale(data_dir, dsn)
    else:
        db_path = Path(args.db) if args.db else (project_root() / "results" / "storage_demo.duckdb")
        db_path.parent.mkdir(parents=True, exist_ok=True)
        run_duckdb(data_dir, db_path)


if __name__ == "__main__":
    main()
