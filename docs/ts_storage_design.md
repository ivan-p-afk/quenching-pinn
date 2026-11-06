# Система хранения временных рядов ЦД закалки — представление данных (ГОСТ 42010)

Проект системы хранения телеметрии цифрового двойника quenching-pinn: обоснование выбора,
модель данных, DDL, развёртывание, клиент. **Финальная (целевая) версия — PostgreSQL 15+ +
TimescaleDB 2.x.** Для локального демо без внешних сервисов — **DuckDB** с идентичной схемой.

---

## 1. Назначение и контекст

ЦД закалки прутка стали 45 (Ø10 мм, 900 °C → закалочная среда) генерирует: временные ряды
датчиков (2 канала, 10 Гц), прогнозы PINN, 2D-поля T(r,z,t) и доли фаз, метаданные моделей
и физические кривые (HTC, зоны кипения). Задача — хранить и запрашивать эти данные с
гарантиями (сжатие, retention, downsampling, SQL) в промышленной СУБД.

## 2. Требования

| # | Требование |
|---|---|
| R1 | Ряды датчиков 10 Гц, объём ~264 000 отсчётов (220 прогонов × 2 × 601), горизонт — рост при потоковых испытаниях |
| R2 | Метаданные прогонов (из `runs.parquet`), версии моделей, HTC-кривые, зоны кипения |
| R3 | Прогнозы PINN для сравнения с измерениями (MAE) |
| R4 | SQL-аналитика: кривые охлаждения, |dT/dt|, сравнение с PINN, агрегаты |
| R5 | Downsampling (1 с → 1 мин), retention, сжатие |
| R6 | 2D-поля T(r,z,t), f — НЕ временные ряды (хранятся в Zarr, связь по `run_id`) |
| R7 | Питон-экосистема (pandas/psycopg), развёртывание без обязательных внешних сервисов для демо |

## 3. Потоки данных

```mermaid
flowchart LR
  GEN[FEM generate_data.py] --> CAT[(Каталог runs.parquet)]
  GEN --> PARQ[sensors/*.parquet 10 Гц]
  GEN --> ZARR[fields/*.zarr T(r,z,t), f]
  CAT --> ETL[Конвейер загрузки]
  PARQ --> ETL
  PINN[PINN checkpoints] --> ETL
  HTC[htc.yaml] --> ETL
  BZ[boiling_zones.yaml] --> ETL
  ETL --> TS[(PostgreSQL+TimescaleDB)]
  ETL --> ZARRDB[(Zarr, ссылка run_id)]
  TS --> Q[SQL / SPC / дашборд]
```

Векторная схема: ряд = (run_id, sensor_id, ts, value). 2D-поля остаются в Zarr
(`run.field_path`), БД хранит только ссылку и метаданные.

## 4. Модель данных

Сущности: **run**, **sensor**, **measurement**, **prediction**, **model_version**,
**htc_curve**, **boiling_zone**. Связи — на ER-диаграмме.

```mermaid
erDiagram
  run ||--o{ measurement : "has"
  run ||--o{ prediction : "scored"
  sensor ||--o{ measurement : "channel"
  sensor ||--o{ prediction : "channel"
  model_version ||--o{ prediction : "produced"
  htc_curve ||--o{ boiling_zone : "zone-curve"
  run {
    text run_id PK
    text scenario
    text medium
    bool zonal
    float bath_c
    float t0_c
    float transfer_s
    float htc_scale
    float noise_sigma_c
    bool nominal
    text sensor_path
    text field_path
    text checksum
    timestamptz generated_at
  }
  sensor {
    int sensor_id PK
    text scenario
    text name
    float r_m
    float z_m
  }
  measurement {
    text run_id FK
    int sensor_id FK
    timestamptz ts
    float time_s
    float value_c
  }
  prediction {
    text run_id FK
    int sensor_id FK
    int model_version_id FK
    timestamptz ts
    float time_s
    float value_c
  }
  model_version {
    int model_version_id PK
    text scenario
    text kind
    text checkpoint
    smallint dim
    float mae_c
    float field_l2
    jsonb metrics_json
    timestamptz trained_at
  }
  htc_curve {
    int htc_curve_id PK
    text name
    float film_h
    float transition_dt_mid
    float nucleate_h_peak
    float convection_coef
  }
  boiling_zone {
    int zone_id PK
    text name
    float z_min_m
    float z_max_m
    int htc_curve_id FK
  }
```

## 5. Сравнение вариантов

| Критерий | Parquet + DuckDB (MVP) | InfluxDB | Apache IoTDB | **PostgreSQL + TimescaleDB** |
|---|---|---|---|---|
| SQL | Да (полный) | Частично (InfluxQL/Flux) | Частично (IoTDB-SQL) | **Полный ANSI SQL** |
| Сжатие | Parquet (zstd) | Высокое | Высокое (по столбцам) | Высокое (native compression) |
| Retention | Вручную | Политики | Политики | `add_retention_policy` |
| Downsampling | Вручную/VIEW | Continuous queries | Непрерывные запросы | Непрерывные агрегаты (materialized) |
| Непрерывные агрегаты | VIEW (пересчёт) | Да | Да | Да (инкрементальные) |
| Python-экосистема | Отличная | Хорошая | Умеренная | **Отличная (psycopg, pandas, SQLAlchemy)** |
| Развёртывание | Без сервисов | Сервер | Сервер (JVM) | Сервер (Docker/WSL2/Cloud) |
| Промышленная применимость | Демо/аналитика | Высокая (метрики) | Высокая (IoT) | **Очень высокая (OLTP+аналитика, экосистема PostgreSQL)** |
| Реляционные метаданные/связи | Да | Нет | Нет | **Да (полноценный SQL, JOIN, FK)** |

**Почему не InfluxDB/IoTDB:** они заточены под чистые метрики, но метаданные прогонов,
моделей, HTC и зон требуют реляционных связей (FK, JOIN) — это сильная сторона PostgreSQL.
**Почему не только Parquet+DuckDB:** нет долговременного сервера, retention/сжатия/непрерывных
агрегатов «из коробки», конкурентного доступа. DuckDB отлично подходит для MVP/аналитики, но
не для целевой промышленной системы.

## 6. Решение

- **Финальная (целевая) версия — PostgreSQL 15+ + TimescaleDB 2.x**: полный SQL + реляционные
  связи, hypertable по времени с партиционированием по `run_id`, непрерывные агрегаты,
  сжатие и retention, отличная Python-экосистема, промышленная применимость.
- **DuckDB — только MVP-демо** с **идентичной моделью данных** (таблицы/VIEW), для запуска
  без внешних сервисов (`scripts/storage_demo.py` по умолчанию).

## 7. DDL TimescaleDB

Полный DDL — `db/schema.sql` (готов к применению). Ключевые элементы:

- `CREATE EXTENSION timescaledb;`
- **hypertable** `measurement` по `ts`, `partitioning_column => 'run_id', number_partitions => 16`
  (хэш-партиционирование по прогонам; каждый прогон — отдельный «чанк»-диапазон во времени).
- **hypertable** `prediction` по тому же принципу.
- Индексы `(run_id, sensor_id, ts DESC)` — точечные выборки кривых.
- **Непрерывный агрегат** `measurement_1min` (1 с → 1 мин: avg/min/max/count) +
  `add_continuous_aggregate_policy(... schedule_interval => '1 minute')`.
- **Сжатие**: `timescaledb.compress`, `compress_segmentby = 'run_id, sensor_id'`,
  `compress_orderby = 'ts DESC'` + `add_compression_policy('measurement','30 days')`.
- **Retention**: `add_retention_policy('measurement','3 years')`.
- Таблицы `model_version` (версии/метрики), `htc_curve` (параметры кипения),
  `boiling_zone` (зоны z, FK на htc_curve), `sensor`, `run`.

MVP-эквивалент для DuckDB — `db/schema_duckdb.sql` (та же модель; hypertable/политики
эмулируются таблицей, VIEW и индексами).

## 8. Поля T(r,z,t) и доли фаз — в Zarr

2D-поля (температура `T`, доли `pearlite/martensite/austenite`) — это НЕ временные ряды
(это многомерные сеточные данные). Хранятся в **Zarr v3** (float32, blosc/zstd), файл
`fields/<run_id>.zarr`; связь с БД — через `run.field_path`. В БД — только ссылка и метаданные.

## 9. Развёртывание TimescaleDB на Windows

| Вариант | Плюсы | Минусы |
|---|---|---|
| **Docker** (`timescale/timescaledb-ha:pg16`) | Быстро, изолировано, одинаково везде | Нужен Docker Desktop |
| **WSL2** (нативный PostgreSQL + TimescaleDB) | Ближе к «нативному» Linux, производительность | Ручная настройка apt/сервиса |
| **Timescale Cloud** | Управляемый, бэкапы/HA «из коробки» | Платно, облако, сетевые задержки |

**Выбор для разработки/демо — Docker** (одна команда, без конфликтов):

```bash
docker run -d --name qpinn-ts -p 5432:5432 \
  -e POSTGRES_PASSWORD=postgres timescale/timescaledb-ha:pg16
export QPINN_DB_DSN='postgresql://postgres:postgres@localhost:5432/postgres'
```

Для продакшена — Timescale Cloud или управляемый PostgreSQL с расширением TimescaleDB.

## 10. Python-клиент и конвейер загрузки

- **Клиент:** `psycopg` (v3, `psycopg[binary]` — отдельный `requirements-db.txt`) + `pandas`.
- **Конвейер** (`scripts/storage_demo.py`):
  1. `runs.parquet` → таблица `run`;
  2. датчики `sensors/*.parquet` (широкий формат) → long-формат `measurement`
     (run_id, sensor_id, ts, time_s, value_c); `ts = база + time_s`;
  3. прогнозы PINN (`checkpoints/pinn_*.pt`) → `prediction`;
  4. метаданные моделей → `model_version`; HTC/зоны → `htc_curve`/`boiling_zone`.
- Загрузка — `COPY ... FROM STDIN` (psycopg3) для скорости; в DuckDB — `INSERT ... BY NAME`.

## 11. Примеры SQL

```sql
-- Кривая охлаждения прогона (центральный датчик)
SELECT time_s, value_c FROM measurement
WHERE run_id = 'oil_20_run00' AND sensor_id = 0 ORDER BY ts;

-- Скорость охлаждения (производная по времени)
SELECT time_s,
       (value_c - lag(value_c) OVER (ORDER BY ts))
       / nullif(time_s - lag(time_s) OVER (ORDER BY ts),0) AS rate_C_s
FROM measurement WHERE run_id='oil_20_run00' AND sensor_id=0 ORDER BY ts;

-- Сравнение с прогнозом PINN (MAE)
SELECT avg(abs(m.value_c - p.value_c)) AS mae_C
FROM measurement m
JOIN prediction p USING (run_id, sensor_id, time_s)
WHERE m.run_id='oil_20_run00' AND m.sensor_id=0;

-- Минутные агрегаты (непрерывный агрегат)
SELECT * FROM measurement_1min
WHERE run_id='oil_20_run00' AND sensor_id=0 ORDER BY bucket;

-- Downsampling на лету (для настраиваемого окна)
SELECT time_bucket('5 seconds', ts) AS bucket, avg(value_c)
FROM measurement WHERE run_id='oil_20_run00' AND sensor_id=0
GROUP BY bucket ORDER BY bucket;
```

## 12. Версионирование и резервное копирование

- **Версии моделей:** таблица `model_version` (checkpoint, `metrics_json`, `trained_at`);
  прогнозы ссылаются на `model_version_id` — воспроизводимость и сравнение версий.
- **Версии данных:** `run.checksum` (sha256 полей) и `run.git_hash` — целостность и трассируемость.
- **Бэкап логический:** `pg_dump -Fc "$QPINN_DB_DSN" -f backup.dump` → `pg_restore`.
- **Бэкап физический / PITR:** непрерывная архивация WAL (`archive_mode=on`, `archive_command`)
  + базовые бэкапы (`pg_basebackup`) → восстановление на момент времени.
- **TimescaleDB:** `pg_dump`/`pg_restore` поддерживают hypertable и непрерывные агрегаты
  (восстановление пересоздаёт политики); для больших объёмов — `timescaledb-backup`.

---

**Итог:** целевая система — PostgreSQL+TimescaleDB (`db/schema.sql`); MVP-демо — DuckDB
с идентичной моделью (`db/schema_duckdb.sql`, `scripts/storage_demo.py`).
