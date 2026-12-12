# quenching-pinn

PINN-цифровой двойник процесса охлаждения при закалке стали 45 (пруток Ø10 мм, 900 °C →
закалочная среда). Эталон — FEM (scikit-fem), суррогат — PINN (PyTorch), контроль качества —
контракты (DbC) и статистический мониторинг (SPC: Шухарт, CUSUM).

## Быстрый старт

### Docker (рекомендуется)

Нужен только Docker (Desktop с `docker compose`). Из корня проекта:

```bash
docker compose up --build
```

Откройте **http://localhost:8937** — Jupyter Lab с корнем проекта (токен не требуется).

Сервисы Compose: `jupyter` (Jupyter Lab) и `timescaledb` (PostgreSQL + TimescaleDB,
порт 5432) — основное хранилище временных рядов телеметрии (DSN передаётся в контейнер
`jupyter` через `QPINN_DB_DSN`).

Команды в контейнере (сервис `jupyter`):

```bash
docker compose run --rm jupyter python -m pytest                 # тесты
docker compose run --rm jupyter python scripts/analytics.py      # аналитика по данным в TimescaleDB
docker compose exec jupyter bash                                 # оболочка в контейнере
docker compose down                                              # остановить
```

Код проекта (`src/`, `notebooks/`, `scripts/`, `configs/`, `tests/`, `pyproject.toml`)
проброшен в контейнер bind-mount'ом (`docker-compose.yml`), поэтому правки в VS Code
подхватываются без пересборки образа. После изменения `.py`-файлов перезапустите ядро
Jupyter (`Kernel → Restart`) или выполните `docker compose restart`. Пересборка
(`docker compose up --build`) нужна только при первом запуске и при изменении зависимостей
(`requirements.txt`).

## Данные и ноутбуки

В репозитории уже есть полный набор `data/processed` (220 прогонов) и обученные чекпоинты
(`checkpoints/`), поэтому все ноутбуки `01…09 (+03b)` работают сразу после запуска. Пример
`data/sample` (2 прогона) также в репозитории. При необходимости данные можно
перегенерировать скриптом (при запуске через Docker генератор дополнительно пишет датчики
и метаданные в TimescaleDB):

```bash
docker compose run --rm jupyter python scripts/generate_data.py --all
```

Полный цикл (данные, обучение PINN, инверсия HTC, SPC, хранилище) и список ноутбуков
`01…09 (+03b)` — в **[docs/RUNBOOK.md](docs/RUNBOOK.md)**.

## Документация

Подробности — в папке [`docs/`](docs/):

- [RUNBOOK.md](docs/RUNBOOK.md) — запуск, полный цикл, CLI, приёмка;
- [architecture.md](docs/architecture.md) — архитектура и развёртывание;
- [physics_notes.md](docs/physics_notes.md) — физические допущения и модель;
- [physics_formulas.md](docs/physics_formulas.md) — реестр формул (LaTeX);
- [plan.md](docs/plan.md) — этапы, теги, карта модулей;
- [ts_storage_design.md](docs/ts_storage_design.md) — хранилище временных рядов (TimescaleDB).

## Структура

```
quenching-pinn/
├── src/qpinn/    physics, solver, pinn, data, registry, contracts, monitoring
├── notebooks/    Jupyter: 01…09 (+03b), пары .py ↔ .ipynb (jupytext)
├── scripts/      generate_data, train_*, analytics, …
├── configs/      YAML: физика, HTC, DOE, PINN
├── data/sample/  пример данных (2 прогона)
├── db/           схема хранилища TimescaleDB (schema.sql)
├── tests/        pytest
├── docs/         RUNBOOK, architecture, physics_notes, physics_formulas, plan, ts_storage_design
└── Dockerfile, docker-compose.yml, requirements.txt
```
