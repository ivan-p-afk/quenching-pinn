# План развития quenching-pinn: этапы, теги, модули

## 1. Этапы (M0–M10 + финальная сборка)

| Этап | Содержание | Ключевые модули | Тег |
|---|---|---|---|
| M0 | Каркас проекта: venv, pyproject, тесты, git | `scripts/bootstrap.bat`, `pyproject.toml` | `v0.0.0` |
| M1 | Физика стали 45, реестр формул (LaTeX) | `physics/{properties,config,htc}`, `registry/formulas` | `v0.1.0` |
| M2 | FEM-эталон (scikit-fem) | `solver/{fem_solver,analytical}` | `v0.2.0` |
| M3 | DOE-генерация (220 прогонов), каталог | `data/{doe,acquisition,storage,generator}`, `registry/catalog` | `v0.3.0` |
| M4 | Контракты Design-by-Contract | `contracts/{checks,decorators}` | `v0.4.0` |
| M5 | PINN 1D-суррогат + оценка робастности | `pinn/{model,data,losses,train,evaluate}` | `v0.5.0` |
| M6 | Инверсная задача (идентификация HTC) | `pinn/inverse`, `scripts/train_inverse.py` | `v0.6.0` |
| M7 | PINN 2D (r,z,t) для зон кипения | `pinn/{data2d,losses2d,train2d}`, `scripts/train_2d.py` | `v0.7.0` |
| M8 | SPC-мониторинг + эксперименты с отказами | `monitoring/{shewhart,cusum,fault_sim}`, `scripts/fault_experiments.py` | `v0.8.0` |
| M9 | Интерактивный дашборд (ipywidgets) | `notebooks/08_dashboard` | `v0.9.0` |
| M10 | Проект и демо хранилища временных рядов | `db/`, `scripts/storage_demo.py`, `docs/ts_storage_design.md` | `v0.10.0` |
| **финал** | Сборка, README, plan, physics_notes, RUNBOOK, аудит | `README.md`, `docs/{plan,physics_notes,RUNBOOK}.md` | **`v1.0.0`** |

## 2. Теги

Соответствие тег → этап (из `git log -1 --format=%s <tag>`):

```
v0.0.0  chore: каркас проекта (M0)
v0.1.0  feat: физическое ядро и реестр формул (M1)
v0.2.0  feat: эталонный FEM-решатель (M2)
v0.3.0  feat: DOE-генерация и каталог (M3)
v0.4.0  feat: контрактный верификатор (M4)
v0.5.0  feat: PINN 1D + оценка робастности (M5)
v0.6.0  feat: инверсная PINN с разбросом оценок (M6)
v0.7.0  feat: PINN 2D для зон кипения (M7)
v0.8.0  feat: SPC-мониторинг и эксперименты с отказами (M8)
v0.9.0  feat: интерактивный дашборд (M9)
v0.10.0 feat: проект и демо хранилища временных рядов (M10)
v1.0.0  final: сборка, документация и аудит (финал)
```

## 3. Карта модулей `src/qpinn/`

- **physics/** — свойства стали, кинетика фаз (TTT/CCT, Koistinen–Marburger), кривые HTC по режимам кипения, зоны кипения; только физика.
- **registry/** — `formulas.py` (все формулы + LaTeX), `catalog.py` (каталог прогонов `runs.parquet`, загрузка датчиков/полей).
- **solver/** — `fem_solver.py` (2D осесимметричный МКЭ, неявный Эйлер), `analytical.py` (ряд Бесселя для верификации).
- **data/** — `doe.py` (латинский гиперкуб), `acquisition.py` (имитатор АСУТП: шум/пропуски/выбросы), `storage.py` (Parquet+Zarr), `generator.py` (прогон FEM+датчики+поля).
- **contracts/** — `checks.py` (проверки DbC), `decorators.py` (pre/postcondition/invariant).
- **pinn/** — `model` (сеть), `data`/`data2d` (загрузка), `losses`/`losses2d` (PDE/НУ/ГУ/данные), `train`/`train2d` (Adam+L-BFGS, GradNorm), `evaluate`/`evaluate`, `inverse` (обратная задача HTC).
- **monitoring/** — `shewhart.py` (I+MR карта), `cusum.py` (k=0.5σ, h=4σ), `fault_sim.py` (инъекции отказов).
- **db/** (корень) — `schema.sql` (TimescaleDB), `schema_duckdb.sql` (MVP).
- **scripts/** — bootstrap, generate_data, train_all, train_2d, train_inverse, fault_experiments, storage_demo, generate_formulas_doc.
- **notebooks/** — 01…09 (+03b), пары `.py`↔`.ipynb` (jupytext).

## 4. Поток данных

```
physics/ ─► solver/FEM ─► data/generator ─► registry/catalog (runs.parquet, sensors/*.parquet, fields/*.zarr)
                                               │
                            ┌──────────────────┼───────────────────┐
                            ▼                  ▼                   ▼
                     pinn (1D/2D/инверсия)  monitoring/SPC     db/ (TimescaleDB/DuckDB)
                            │                  │                   │
                            └────────► notebooks 04–09 / dashboard / storage_demo ◄┘
```
