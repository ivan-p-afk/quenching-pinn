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

Откройте **http://localhost:8888** — Jupyter Lab с корнем проекта (токен не требуется).

Команды в контейнере (сервис `jupyter`):

```bash
docker compose run --rm jupyter python -m pytest    # тесты
docker compose exec jupyter bash                    # оболочка в контейнере
docker compose down                                 # остановить
```

### Без Docker (venv)

Нужен Python 3.12 (Windows):

```bash
scripts/bootstrap.bat        # .venv + зависимости + ядро Jupyter "qpinn"
.venv\Scripts\activate
jupyter lab                  # → http://localhost:8888
```

Linux/macOS: `python3.12 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt && pip install -e .` (подробнее — `docs/RUNBOOK.md`).

## Данные и ноутбуки

В образе уже есть пример `data/sample` (2 прогона), поэтому ноутбуки `01`, `02`, `03b`, `04`
работают сразу после запуска. Полный набор (220 прогонов) генерируется скриптом:

```bash
docker compose run --rm jupyter python scripts/generate_data.py --all
```

Полный цикл (данные, обучение PINN, инверсия HTC, SPC, хранилище) и список ноутбуков
`01…09 (+03b)` — в **[docs/RUNBOOK.md](docs/RUNBOOK.md)**.

## Структура

```
quenching-pinn/
├── src/qpinn/    physics, solver, pinn, data, registry, contracts, monitoring
├── notebooks/    Jupyter: 01…09 (+03b), пары .py ↔ .ipynb (jupytext)
├── scripts/      bootstrap, generate_data, train_*, storage_demo, …
├── configs/      YAML: физика, HTC, DOE, PINN
├── data/sample/  пример данных (2 прогона)
├── tests/        pytest
├── docs/         RUNBOOK, architecture, physics_notes, physics_formulas, plan, ts_storage_design
└── Dockerfile, docker-compose.yml, requirements.txt
```
