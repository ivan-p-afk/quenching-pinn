# quenching-pinn

PINN-цифровой двойник процесса охлаждения при закалке стали.

## Цель проекта
Построить суррогатную модель теплового состояния заготовки при закалке, которая
воспроизводит эталонное решение МКЭ (FEM) и позволяет быстро оценивать поля
температуры и кривые теплового потока. Качество данных и модели контролируется
контрактами (Design-by-Contract) и статистическим мониторингом (SPC: карты
Шухарта, CUSUM).

## Стек
- Python 3.12, виртуальное окружение venv (см. `scripts/bootstrap.bat`).
- numpy, scipy, pandas, pyarrow, zarr — обработка данных.
- scikit-fem — эталонный FEM-решатель.
- torch (CPU) — PINN-суррогат (device-agnostic: CUDA при наличии, иначе CPU).
- duckdb — хранилище временных рядов и запросы.
- matplotlib, ipywidgets, jupyterlab — визуализация и дашборды.
- pytest — тесты; jupytext/nbstripout — версионирование ноутбуков.

## Структура
- `src/qpinn/` — исходный код: physics, registry, solver, acquisition, data,
  contracts, pinn, monitoring, utils.
- `notebooks/` — учебно-демонстрационные ноутбуки.
- `docs/` — документация (`RUNBOOK.md`, `architecture.md`, `physics_formulas.md`).
- `tests/` — автотесты; `scripts/` — утилиты сборки; `configs/` — YAML-конфиги.
- `data/{raw,processed,sample}` — сырые/обработанные данные и пример.

## Запуск
Полное руководство — [docs/RUNBOOK.md](docs/RUNBOOK.md). Кратко:
1. `scripts/bootstrap.bat` — создать `.venv` и установить зависимости.
2. `.venv\Scripts\activate` — активировать окружение.
3. `python -m pytest` — прогнать тесты.

## Этапы развития
1. **M0** — каркас проекта, окружение, тесты.
2. **M1** — физика и формулы (`registry/formulas.py` + `docs/physics_formulas.md`).
3. **M2** — FEM-эталон (`solver`).
4. **M3** — генерация данных по DOE (11 сценариев × 20 прогонов), каталог (`registry/catalog.py`).
5. **M4–M5** — PINN-ядро (`pinn`) и обучение суррогата.
6. **M6** — инверсная задача (идентификация HTC).
7. **M7** — SPC-мониторинг (`monitoring`), эксперименты с отказами датчиков.
8. **M8–M9** — дашборд, интеграция, документация.


## Контракты (Design by Contract)

Контракты применяются **в рантайме** и при нарушении блокируют расчёт с диагнозом
`[код] (модуль): причина`. Проверки — в `src/qpinn/contracts/` (подключены в
`acquisition`, `generator`, `catalog`, `generate_data`).

```python
import numpy as np
from qpinn.contracts import ContractViolation, check_temperature_range, check_phase_fractions

# «сломанный» датчик: 1500 °C вне допустимого диапазона [20; 1000] °C
try:
    check_temperature_range(np.array([900.0, 1500.0]))
except ContractViolation as e:
    print(e)   # [TEMP_RANGE] (acquisition): температура 900.0..1500.0 °C выходит за [20, 1000] °C

# «битый» прогон: доли фаз не суммируются в 1
try:
    check_phase_fractions(np.array([0.5]), np.array([0.5]), np.array([0.5]))
except ContractViolation as e:
    print(e)   # [PHASE_SUM] (solver): Σf ≠ 1 ...
```
