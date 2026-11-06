-- =====================================================================
-- quenching-pinn: хранилище временных рядов (TimescaleDB 2.x, PostgreSQL 15+)
-- Финальная (целевая) версия. Применение: psql "$QPINN_DB_DSN" -f db/schema.sql
-- Поля T(r,z,t) и доли фаз — в Zarr (см. run.field_path), не в БД.
-- =====================================================================
CREATE EXTENSION IF NOT EXISTS timescaledb;

-- ---------- Справочники / метаданные ----------
CREATE TABLE IF NOT EXISTS run (
    run_id        TEXT PRIMARY KEY,
    scenario      TEXT NOT NULL,
    medium        TEXT NOT NULL,
    zonal         BOOLEAN NOT NULL DEFAULT FALSE,
    bath_c        DOUBLE PRECISION NOT NULL,
    t0_c          DOUBLE PRECISION NOT NULL,
    transfer_s    DOUBLE PRECISION NOT NULL,
    htc_scale     DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    noise_sigma_c DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    nominal       BOOLEAN NOT NULL DEFAULT FALSE,
    sensor_path   TEXT NOT NULL,
    field_path    TEXT NOT NULL,
    checksum      TEXT,
    generated_at  TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS sensor (
    sensor_id SERIAL PRIMARY KEY,
    scenario  TEXT NOT NULL,
    name      TEXT NOT NULL,
    r_m       DOUBLE PRECISION NOT NULL,
    z_m       DOUBLE PRECISION NOT NULL,
    UNIQUE (scenario, name)
);

CREATE TABLE IF NOT EXISTS model_version (
    model_version_id SERIAL PRIMARY KEY,
    scenario         TEXT NOT NULL,
    kind             TEXT NOT NULL CHECK (kind IN ('1D','2D')),
    checkpoint       TEXT NOT NULL,
    dim              SMALLINT NOT NULL DEFAULT 2,
    mae_c            DOUBLE PRECISION,
    field_l2         DOUBLE PRECISION,
    metrics_json     JSONB,
    trained_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS htc_curve (
    htc_curve_id      SERIAL PRIMARY KEY,
    name              TEXT NOT NULL UNIQUE,
    film_h            DOUBLE PRECISION NOT NULL,
    transition_dt_mid DOUBLE PRECISION NOT NULL,
    transition_width  DOUBLE PRECISION NOT NULL,
    nucleate_h_peak   DOUBLE PRECISION NOT NULL,
    nucleate_dt_peak  DOUBLE PRECISION NOT NULL,
    nucleate_width    DOUBLE PRECISION NOT NULL,
    convection_coef   DOUBLE PRECISION NOT NULL,
    convection_eps    DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS boiling_zone (
    zone_id      SERIAL PRIMARY KEY,
    name         TEXT NOT NULL,
    label        TEXT,
    z_min_m      DOUBLE PRECISION NOT NULL,
    z_max_m      DOUBLE PRECISION NOT NULL,
    htc_curve_id INTEGER NOT NULL REFERENCES htc_curve(htc_curve_id)
);

-- ---------- Гибертаблица измерений (10 Гц), партиционирование по run_id ----------
CREATE TABLE IF NOT EXISTS measurement (
    run_id    TEXT NOT NULL REFERENCES run(run_id),
    sensor_id INTEGER NOT NULL REFERENCES sensor(sensor_id),
    ts        TIMESTAMPTZ NOT NULL,
    time_s    DOUBLE PRECISION NOT NULL,
    value_c   DOUBLE PRECISION NOT NULL
);
SELECT create_hypertable('measurement', 'ts',
    partitioning_column => 'run_id', number_partitions => 16,
    if_not_exists => TRUE, migrate_data => TRUE);
CREATE INDEX IF NOT EXISTS ix_measurement_run_sensor_ts
    ON measurement (run_id, sensor_id, ts DESC);

-- ---------- Гибертаблица прогнозов PINN ----------
CREATE TABLE IF NOT EXISTS prediction (
    run_id           TEXT NOT NULL REFERENCES run(run_id),
    sensor_id        INTEGER NOT NULL REFERENCES sensor(sensor_id),
    model_version_id INTEGER NOT NULL REFERENCES model_version(model_version_id),
    ts               TIMESTAMPTZ NOT NULL,
    time_s           DOUBLE PRECISION NOT NULL,
    value_c          DOUBLE PRECISION NOT NULL
);
SELECT create_hypertable('prediction', 'ts',
    partitioning_column => 'run_id', number_partitions => 16,
    if_not_exists => TRUE, migrate_data => TRUE);
CREATE INDEX IF NOT EXISTS ix_prediction_run_sensor_ts
    ON prediction (run_id, sensor_id, ts DESC);

-- ---------- Непрерывный агрегат 1 с -> 1 мин ----------
CREATE MATERIALIZED VIEW IF NOT EXISTS measurement_1min
WITH (timescaledb.continuous) AS
SELECT time_bucket(INTERVAL '1 minute', ts) AS bucket,
       run_id, sensor_id,
       avg(value_c) AS avg_c, min(value_c) AS min_c,
       max(value_c) AS max_c, count(*) AS n
FROM measurement
GROUP BY bucket, run_id, sensor_id
WITH NO DATA;
SELECT add_continuous_aggregate_policy('measurement_1min',
    start_offset => INTERVAL '30 days', end_offset => INTERVAL '1 minute',
    schedule_interval => INTERVAL '1 minute', if_not_exists => TRUE);

-- ---------- Сжатие и retention ----------
ALTER TABLE measurement SET (
    timescaledb.compress,
    timescaledb.compress_segmentby = 'run_id, sensor_id',
    timescaledb.compress_orderby = 'ts DESC'
);
SELECT add_compression_policy('measurement', INTERVAL '30 days', if_not_exists => TRUE);
SELECT add_retention_policy('measurement', INTERVAL '3 years', if_not_exists => TRUE);
