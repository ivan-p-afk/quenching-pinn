# quenching-pinn

PINN-цифровой двойник процесса охлаждения при закалке стали 45 (пруток Ø10 мм,
900 °C → закалочная среда). Эталон — FEM (scikit-fem), суррогат — PINN (PyTorch),
контроль качества — контракты (DbC) и статистический мониторинг (SPC: Шухарт, CUSUM).

## Запуск (Docker)

Требуется Docker Desktop с `docker compose`. Из корня проекта:

```bash
docker compose up --build
```

Откройте **http://localhost:8937** — Jupyter Lab с корнем проекта (токен не нужен).
Сервисы: `jupyter` (Jupyter Lab) и `timescaledb` (PostgreSQL + TimescaleDB, порт 5432).

## Проверка

```bash
docker compose run --rm jupyter python -m pytest    # тесты
```

В Jupyter ядро выбирается автоматически. Все ноутбуки `01…09 (+03b)` работают сразу:
`data/processed` (220 прогонов) и обученные чекпоинты (`checkpoints/`) уже в репозитории.

## Состав

- `src/qpinn/` — физика, FEM-решатель, PINN (1D/2D), каталог, контракты, SPC;
- `notebooks/` — `01…09 (+03b)`: данные → FEM → PINN → инверсия HTC → SPC → дашборд → хранилище;
- `scripts/` — генерация данных, обучение (1D/2D/инверсия), отказы, аналитика;
- `configs/`, `data/sample/`, `db/schema.sql`, `tests/`, `results/`.

## Документация

- [docs/RUNBOOK.md](docs/RUNBOOK.md) — полный цикл, CLI и приёмка;
- [docs/physics_notes.md](docs/physics_notes.md) / [physics_formulas.md](docs/physics_formulas.md) — физика и формулы;
- [docs/architecture.md](docs/architecture.md) — архитектура;
- [docs/ts_storage_design.md](docs/ts_storage_design.md) — хранилище временных рядов.
