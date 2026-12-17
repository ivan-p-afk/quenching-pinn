# Структура quenching-pinn: модули и поток данных

## 1. Карта модулей `src/qpinn/`

- **physics/** — свойства стали, кинетика фаз (TTT/CCT, Koistinen–Marburger), кривые HTC по режимам кипения, зоны кипения; только физика.
- **registry/** — `formulas.py` (все формулы + LaTeX), `catalog.py` (каталог прогонов `runs.parquet`, загрузка датчиков/полей).
- **solver/** — `fem_solver.py` (2D осесимметричный МКЭ, неявный Эйлер), `analytical.py` (ряд Бесселя для верификации).
- **data/** — `doe.py` (латинский гиперкуб), `acquisition.py` (имитатор АСУТП: шум/пропуски/выбросы), `storage.py` (Parquet+Zarr), `generator.py` (прогон FEM+датчики+поля).
- **contracts/** — `checks.py` (проверки DbC), `decorators.py` (pre/postcondition/invariant).
- **pinn/** — `model` (сеть), `data`/`data2d` (загрузка), `losses`/`losses2d` (PDE/НУ/ГУ/данные), `train`/`train2d` (Adam+L-BFGS, GradNorm), `evaluate`, `inverse` (обратная задача HTC).
- **monitoring/** — `shewhart.py` (I+MR карта), `cusum.py` (k=0.5σ, h=4σ), `fault_sim.py` (инъекции отказов).
- **db/** (корень) — `schema.sql` (TimescaleDB).
- **scripts/** — generate_data, train_all, train_2d, train_inverse, fault_experiments, analytics, generate_formulas_doc.
- **notebooks/** — 01…09 (+03b), пары `.py`↔`.ipynb` (jupytext).

## 2. Поток данных

```
physics/ ─► solver/FEM ─► data/generator ─► registry/catalog (runs.parquet, sensors/*.parquet, fields/*.zarr)
                                               │
                            ┌──────────────────┼───────────────────┐
                            ▼                  ▼                   ▼
                     pinn (1D/2D/инверсия)  monitoring/SPC     db/ (TimescaleDB)
                            │                  │                   │
                            └────────► notebooks 04–09 / dashboard / analytics ◄┘
```
