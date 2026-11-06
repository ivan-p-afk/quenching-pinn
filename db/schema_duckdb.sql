-- =====================================================================
-- quenching-pinn: MVP-схема на DuckDB (идентична модели TimescaleDB,
-- но без hypertable/continuous aggregate/compression/retention — их
-- эмулируют таблицы, VIEW и индексы). Применение: con.execute(open(this).read())
-- =====================================================================
CREATE TABLE IF NOT EXISTS run (
    run_id        VARCHAR PRIMARY KEY,
    scenario      VARCHAR NOT NULL,
    medium        VARCHAR NOT NULL,
    zonal         BOOLEAN DEFAULT FALSE,
    bath_c        DOUBLE NOT NULL,
    t0_c          DOUBLE NOT NULL,
    transfer_s    DOUBLE NOT NULL,
    htc_scale     DOUBLE DEFAULT 1.0,
    noise_sigma_c DOUBLE DEFAULT 1.0,
    nominal       BOOLEAN DEFAULT FALSE,
    sensor_path   VARCHAR NOT NULL,
    field_path    VARCHAR NOT NULL,
    checksum      VARCHAR,
    generated_at  TIMESTAMP
);

CREATE TABLE IF NOT EXISTS sensor (
    sensor_id INTEGER PRIMARY KEY,
    scenario  VARCHAR NOT NULL,
    name      VARCHAR NOT NULL,
    r_m       DOUBLE NOT NULL,
    z_m       DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS model_version (
    model_version_id INTEGER PRIMARY KEY,
    scenario         VARCHAR NOT NULL,
    kind             VARCHAR NOT NULL,
    checkpoint       VARCHAR NOT NULL,
    dim              INTEGER DEFAULT 2,
    mae_c            DOUBLE,
    field_l2         DOUBLE,
    metrics_json     VARCHAR,
    trained_at       TIMESTAMP
);

CREATE TABLE IF NOT EXISTS htc_curve (
    htc_curve_id      INTEGER PRIMARY KEY,
    name              VARCHAR UNIQUE,
    film_h            DOUBLE NOT NULL,
    transition_dt_mid DOUBLE NOT NULL,
    transition_width  DOUBLE NOT NULL,
    nucleate_h_peak   DOUBLE NOT NULL,
    nucleate_dt_peak  DOUBLE NOT NULL,
    nucleate_width    DOUBLE NOT NULL,
    convection_coef   DOUBLE NOT NULL,
    convection_eps    DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS boiling_zone (
    zone_id      INTEGER PRIMARY KEY,
    name         VARCHAR NOT NULL,
    label        VARCHAR,
    z_min_m      DOUBLE NOT NULL,
    z_max_m      DOUBLE NOT NULL,
    htc_curve_id INTEGER
);

CREATE TABLE IF NOT EXISTS measurement (
    run_id    VARCHAR NOT NULL,
    sensor_id INTEGER NOT NULL,
    ts        TIMESTAMP NOT NULL,
    time_s    DOUBLE NOT NULL,
    value_c   DOUBLE NOT NULL
);

CREATE TABLE IF NOT EXISTS prediction (
    run_id           VARCHAR NOT NULL,
    sensor_id        INTEGER NOT NULL,
    model_version_id INTEGER NOT NULL,
    ts               TIMESTAMP NOT NULL,
    time_s           DOUBLE NOT NULL,
    value_c          DOUBLE NOT NULL
);

-- downsampling-агрегат (эмуляция непрерывного агрегата TimescaleDB)
CREATE OR REPLACE VIEW measurement_1min AS
SELECT time_bucket(INTERVAL '1 minute', ts) AS bucket,
       run_id, sensor_id,
       avg(value_c) AS avg_c, min(value_c) AS min_c,
       max(value_c) AS max_c, count(*) AS n
FROM measurement
GROUP BY bucket, run_id, sensor_id;

CREATE INDEX IF NOT EXISTS ix_measurement ON measurement (run_id, sensor_id, ts);
CREATE INDEX IF NOT EXISTS ix_prediction ON prediction (run_id, sensor_id, ts);
