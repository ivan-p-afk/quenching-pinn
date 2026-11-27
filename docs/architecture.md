# Архитектура quenching-pinn

Архитектурное описание-заготовка в духе ISO/IEC/IEEE 42010 (ГОСТ Р 57100).
Схемы черновые и уточняются по мере развития проекта (этап M0 → v1.0.0).

## 1. Диаграмма компонентов (UML, mermaid)

```mermaid
flowchart TD
    CFG[configs/*.yaml<br/>параметры физики и DOE]

    subgraph Сборданных[Сбор данных]
        ACQ[acquisition<br/>генерация прогонов по DOE]
    end

    CON[Контрактный верификатор<br/>contracts]
    FEM[FEM-эталон<br/>solver]
    PINN[PINN-ядро<br/>pinn]
    KIN[Кинетика фаз и HTC<br/>physics]
    SPC[SPC-монитор<br/>monitoring]
    CAT[(Каталог прогонов<br/>registry/catalog)]

    CFG --> ACQ
    ACQ --> CON
    CON --> CAT
    KIN --> FEM
    KIN --> PINN
    CAT --> FEM
    CAT --> PINN
    FEM -. эталон .-> PINN
    FEM --> SPC
    PINN --> SPC
```

## 2. Логическое представление (ГОСТ 42010)
Ответственность компонентов (заготовка — схема/таблица по мере развития):
- **Сбор данных (acquisition)** — генерация временных рядов и полей по плану DOE.
- **Контрактный верификатор (contracts)** — DbC-проверки входов/выходов в рантайме.
- **FEM-эталон (solver)** — эталонное решение МКЭ (scikit-fem).
- **PINN-ядро (pinn)** — суррогатная нейросеть (PyTorch, device-agnostic).
- **Кинетика фаз (physics)** — определяющие соотношения, кривые HTC по режимам кипения.
- **SPC-монитор (monitoring)** — контрольные карты Шухарта и CUSUM.

## 3. Представление данных
(заготовка) Потоки данных: сырые прогоны → контракты → каталог
(`data/processed/runs.parquet`) → обучение FEM/PINN → отчёты SPC (`results/`).
Параллельно генератор и обучение аддитивно пишут временные ряды и прогнозы в TimescaleDB
(аналитика — `scripts/analytics.py`); чтение проекта остаётся файловым (Parquet/Zarr).
Внутри расчёта температура в К; в данных и на графиках — °C.

## 4. Представление развёртывания
(заготовка) Основной способ — Docker (`Dockerfile`, `docker-compose.yml`): образ
`python:3.12-slim` с зависимостями из `requirements.txt`, пакетом `qpinn` (editable)
и JupyterLab на порту 8937; данные/чекпоинты — в томах. Хранилище временных рядов —
сервис `timescaledb` (PostgreSQL + TimescaleDB, том `tsdata`), схема — `db/schema.sql`.
Запуск — только через Docker (локальный venv не используется). CPU-инференс torch;
данные и чекпоинты вне git, регенерируются из `scripts/`.
