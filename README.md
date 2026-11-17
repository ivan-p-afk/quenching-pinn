# quenching-pinn

PINN-цифровой двойник процесса охлаждения при закалке стали 45 (пруток Ø10 мм, 900 °C →
закалочная среда). Эталон — FEM (scikit-fem), суррогат — PINN (PyTorch, CPU/CUDA), контур
качества — контракты (Design-by-Contract) и статистический мониторинг (SPC: Шухарт, CUSUM).

Полное руководство по запуску — [docs/RUNBOOK.md](docs/RUNBOOK.md).

## Быстрый старт (Docker, рекомендуется)

Нужен только установленный Docker (Desktop с `docker compose`). Из корня проекта:

```bash
docker compose up --build
```

Затем откройте в браузере **http://localhost:8888** — Jupyter Lab с корнем проекта
(`notebooks/`, `data/sample/`, `src/`). Токен не требуется: порт проброшен только на localhost.

Команды внутри контейнера (сервис `jupyter`):

```bash
docker compose run --rm jupyter python -m pytest                      # тесты
docker compose run --rm jupyter python scripts/generate_data.py --scenario oil_20 --n-runs 2
docker compose exec jupyter bash                                      # оболочка в контейнере
docker compose down                                                   # остановить
```

`data/raw/`, `data/processed/`, `checkpoints/` и `results/` смонтированы томами (см.
`docker-compose.yml`), поэтому сгенерированные данные и модели сохраняются между пересборками.
Пример `data/sample/` запечён в образ — ноутбуки 03b/04/07 работают сразу после старта.
Образ в GitHub не коммитится: он собирается из `Dockerfile` и `requirements.txt`
(версии библиотек зафиксированы).

### Альтернатива: локальный запуск без Docker (venv)

Python 3.12 + `scripts/bootstrap.bat` (создаст `.venv`, поставит зависимости и ядро `qpinn`),
затем `.venv\Scripts\activate` и `jupyter lab`. Подробно — [docs/RUNBOOK.md](docs/RUNBOOK.md).

## Стек
Python 3.12, venv; numpy/scipy/pandas/pyarrow/zarr; scikit-fem (FEM); torch (CPU, device-agnostic);
duckdb (+ PostgreSQL/TimescaleDB — целевое хранилище); matplotlib/ipywidgets/ipympl/jupyterlab;
pytest; jupytext/nbstripout.

## Структура
```
quenching-pinn/
├── configs/     steel45, htc, boiling_zones, scenarios, doe, pinn, pinn_2d, inverse (YAML)
├── data/        raw/, processed/ (в git нет), sample/ (пример ≤5 МБ)
├── db/          schema.sql (TimescaleDB), schema_duckdb.sql (MVP)
├── docs/        RUNBOOK, plan, physics_notes, architecture, physics_formulas, ts_storage_design
├── notebooks/   01…09 (+03b), пары .py↔.ipynb (jupytext)
├── scripts/     bootstrap.bat, generate_data, train_all, train_2d, train_inverse,
│                fault_experiments, storage_demo, generate_formulas_doc
├── src/qpinn/   physics, registry, solver, data, contracts, pinn, monitoring
├── tests/       pytest
└── pyproject.toml, requirements.txt, requirements-db.txt, Dockerfile, docker-compose.yml
```

## Схема данных (поток)
```
physics ─► solver/FEM ─► data/generator ─► registry/catalog
   runs.parquet (метаданные, 220) · sensors/*.parquet (10 Гц) · fields/*.zarr (T(r,z,t), фазы)
                                   │
        ┌──────────────────────────┼────────────────────────────┐
        ▼                          ▼                            ▼
  pinn (1D/2D/инверсия)      monitoring/SPC               db/ (TimescaleDB / DuckDB)
        │                          │                            │
        └──────────► notebooks 04–09 · dashboard · storage_demo ◄┘
```

## Воспроизведение (все этапы)
```bash
scripts/bootstrap.bat                    # 1. окружение (.venv + зависимости + ядро qpinn)
.venv\Scripts\activate
python -m pytest                         #    тесты
python scripts/generate_data.py --all    # 2. данные: 220 прогонов (~52 МБ)
python scripts/train_all.py --all --epochs 2000   # 3. PINN: 9 равномерных (1D) + 2 зональных (2D)
python scripts/train_inverse.py --all    # 4. обратная задача HTC (опц., ночь)
python scripts/fault_experiments.py --scenario oil_20   # 5. SPC-отказы (опц.)
python scripts/storage_demo.py           # 6. хранилище, DuckDB (опц.; без Docker)
# 7. ноутбуки: jupyter lab → 01…09 (+03b), Kernel → Restart & Run All
```

## Команды
| Задача | Команда |
|---|---|
| Окружение | `scripts/bootstrap.bat` |
| Тесты | `python -m pytest` |
| Каталог | `python -m qpinn.registry list` |
| Данные | `python scripts/generate_data.py --all` (быстро: `--scenario oil_20 --n-runs 2`) |
| Обучение 1D+2D | `python scripts/train_all.py --all --epochs 2000` |
| Обучение 2D | `python scripts/train_2d.py --all` |
| Инверсия HTC | `python scripts/train_inverse.py --all` |
| SPC-отказы | `python scripts/fault_experiments.py --scenario oil_20` |
| Хранилище DuckDB | `python scripts/storage_demo.py` |
| Хранилище TimescaleDB | `python scripts/storage_demo.py --timescale` (DSN `QPINN_DB_DSN`) |
| Формулы LaTeX | `python scripts/generate_formulas_doc.py` |

## Ноутбуки
01 физика · 02 FEM · 03 синтетика · 03b каталог · 04 PINN 1D · 05 инверсия · 06 PINN 2D ·
07 SPC · 08 дашборд · 09 хранилище (все — Restart & Run All).

## Документация
- [docs/RUNBOOK.md](docs/RUNBOOK.md) — запуск, полный цикл, проверка на чистой машине.
- [docs/plan.md](docs/plan.md) — этапы, теги v0.0.0…v1.0.0, модули.
- [docs/physics_notes.md](docs/physics_notes.md) — физические допущения.
- [docs/ts_storage_design.md](docs/ts_storage_design.md) — представление данных (ГОСТ 42010).
- [docs/architecture.md](docs/architecture.md), [docs/physics_formulas.md](docs/physics_formulas.md).

## Контракты (Design by Contract)
Применяются в рантайме; при нарушении блокируют расчёт с диагнозом `[код] (модуль): причина`.
Проверки — `src/qpinn/contracts/` (подключены в acquisition, generator, catalog, generate_data).

```python
import numpy as np
from qpinn.contracts import ContractViolation, check_temperature_range, check_phase_fractions

try:
    check_temperature_range(np.array([900.0, 1500.0]))
except ContractViolation as e:
    print(e)   # [TEMP_RANGE] (acquisition): температура ... выходит за [20, 1000] °C
```
