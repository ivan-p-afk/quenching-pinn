# Запуск проекта quenching-pinn

PINN-цифровой двойник процесса охлаждения при закалке стали.
Эталонная модель — FEM (scikit-fem), суррогат — PINN (PyTorch), контур качества —
контракты (DbC) и статистический мониторинг (Шухарт, CUSUM).
Все команды актуальны для финальной сборки v1.0.0 — все скрипты и ноутбуки присутствуют.

## Запуск через Docker (рекомендуется)

Требуется только Docker (Desktop с `docker compose`). Из корня проекта:

```bash
docker compose up --build
```

- Собирается образ (`Dockerfile`: `python:3.12-slim` + зависимости из `requirements.txt`
  + пакет `qpinn` в editable-режиме + ядро Jupyter `qpinn`).
- Открыть **http://localhost:8888** — Jupyter Lab с корнем проекта; токен не требуется.
- В ноутбуках ядро выбирается автоматически (окружение контейнера).

Команды в контейнере (сервис `jupyter`):

```bash
docker compose run --rm jupyter python -m pytest
docker compose run --rm jupyter python scripts/generate_data.py --scenario oil_20 --n-runs 2
docker compose run --rm jupyter python scripts/train_all.py --scenario oil_20 --epochs 200
docker compose exec jupyter bash
docker compose down
```

Тома `./data/raw`, `./data/processed`, `./checkpoints`, `./results` подключены в
`docker-compose.yml` и сохраняют результаты на хосте между перезапусками и пересборками.
Пример `data/sample/` запечён в образ — ноутбуки 01, 02, 03b, 04 работают сразу; 05–09 требуют полного набора (`generate_data.py --all`).

## Требования
- Docker Desktop с `docker compose` — для запуска через Docker (рекомендуемый путь), ИЛИ
- Windows 10/11 + Python 3.12 (с python.org; галочку «Add python.exe to PATH» НЕ ставить —
  используется launcher py) — для локального запуска через venv
- Доступ в интернет при первой сборке образа / установке зависимостей

## 1. Получение кода
git clone <URL_репозитория>
cd quenching-pinn
(или распаковать архив в папку и открыть терминал в ней)

## 2. Создание окружения (один раз)
PowerShell/CMD в корне проекта:
scripts/bootstrap.bat
Скрипт создаст .venv (через py -3.12), установит зависимости из requirements.txt
(версии закреплены), пакет qpinn в editable-режиме и зарегистрирует ядро Jupyter
`qpinn` (Python 3.12). Перерегистрировать ядро без переустановки:
`scripts\install_kernel.bat`

Активация окружения при последующих запусках:
.venv\Scripts\activate

### Запуск ноутбуков
jupyter lab
# или: jupyter notebook
Открыв ноутбук, выберите ядро «Python 3.12 (qpinn)»:
- Jupyter: Kernel → Change Kernel → Python 3.12 (qpinn);
- VS Code: вверху ноутбука имя ядра → Python 3.12 (qpinn), либо
  Ctrl+Shift+P → Python: Select Interpreter → .venv (Python 3.12.10).
Затем Kernel → Restart Kernel → Run All.

## 3. Проверка работоспособности
python -m pytest                                    # тесты
python -m qpinn.registry list --scenario oil_20     # каталог прогонов (после M3)
python -m qpinn.registry list --run water_20_run00  # один прогон
python scripts/generate_data.py --help              # справка по генерации (после M3)
python scripts/train_all.py --scenario oil_20 --epochs 1500   # быстрый PINN (M5)

## 4. Полный цикл (минимальный путь)
python scripts/generate_data.py --all               # 220 прогонов, ~50 МБ (длительный FEM-расчёт)
# Примечание: генерация water_40 (переохлаждение T<bath на грубой сетке) и polymer_40/60
# (энергобаланс 1.3–1.7% > 1%) может пропускаться с предупреждением — известные ограничения
# FEM-решателя на текущих контрактах M4; существующий data/processed (M3) содержит все 220.
python -m qpinn.registry list                       # проверка каталога (220 записей)
python scripts/train_all.py --all --epochs 2000     # 11 сценариев: 9 равномерных (1D) + 2 зональных (2D)
jupyter lab
- notebooks/04_pinn_baseline.ipynb → Run All — обучение/оценка PINN, MAE на датчиках.
- notebooks/03b_dataset_browser.ipynb → Run All — каталог и просмотр данных.
- notebooks/08_dashboard.ipynb → Run All — интерактивный дашборд.
- Остальные ноутбуки 01…09 (+03b) выполняются по порядку и содержат объяснения.

PINN (M5): сеть 6×64 (tanh), вход (r,t) нормированные на (R, t_end), выход T.
Лоссы: невязка PDE (1D-радиальная, источник q_фаз из FEM), НУ (T=T0), ГУ
3-го рода (кривая кипения h(T_s)), данные датчиков; адаптивные веса (GradNorm-lite).
Оптимизация: Adam (косинус LR 1e-3→1e-4) + L-BFGS. Обучение — на run00 сценария
(данные через `qpinn.registry.catalog`; по умолчанию data/processed, иначе data/sample).
Зональные сценарии (T(r,z,t), h(z)) — 2D-постановка (см. §9).
Вывод CLI: `[сценарий] MAE номинал (run00): X °C | по N прогонам: mean ± std °C`.
Контроль качества: MAE на датчиках ≤ 5 °C на номинале; таблица робастности —
mean±std MAE по 20 прогонам сценария (модель обучена на run00):

## 5. Обратная задача (идентификация HTC)
python scripts/train_inverse.py --all                         # ночной: water_20/oil_20 (20), прочие 7 (5)
python scripts/train_inverse.py --scenario oil_20 --max-runs 2 --epochs 600   # быстрая проверка
Обучение — ТОЛЬКО по датчику в центре (r=0); T_mid (r=4 мм ≈ 1 мм от поверхности) — holdout.
Обучаемые параметры кривой кипения (3–5): film.h, nucleate.h_peak, nucleate.dT_peak,
convection.coef, transition.dT_mid (лог-шкала от номинала; `configs/inverse.yaml`).
Результаты: results/inverse/inverse_runs.csv, inverse_summary.csv, boxplot_params.png.
Разбор — notebooks/05_pinn_inverse.ipynb.
Приёмка: параметры в ±30 % (номинал), holdout ≤ 5 °C. Нефть — 2.8 °C / ±14 %; вода — у
порога (~5–6 °C; жёсткий фронт t≈5–20 с, нужен бюджет epochs 3000). Зональные (h(z)) — 2D (см. §9).

## 6. Эксперименты с отказами датчиков (SPC)
python scripts/fault_experiments.py --scenario oil_20   # таблица + графики в results/monitoring/
SPC (monitoring): карта Шухарта (I+MR, mu±3σ) и CUSUM (k=0.5σ, h=4σ). Базовые линии — по 20
здоровым прогонам (sigma — внутри-прогонная вариативность). Отказы: залипание, дрейф +0.05°C/с,
выбросы, пропадание канала, подмена среды (масло→вода), деградация модели (старый чекпоинт).
Контракты (M4) работают параллельно: грубые нарушения — мгновенно, малые дрейфы — CUSUM.
Разбор — notebooks/07_spc_monitoring.ipynb. Свойства карт проверены tests/test_monitoring.py
(CUSUM ловит малый сдвиг раньше Шухарта; Шухарт — одиночный выброс). На реальных невязках
ограничение: DOE-разброс номинальной модели (~17°C) доминирует над малыми отказами (докум.).

## 7. Хранилище временных рядов (демо)
# MVP (DuckDB, без внешних сервисов) — грузит каталог, запросы (кривые/скорость/PINN/агрегаты):
python scripts/storage_demo.py
# Финальная версия (PostgreSQL+TimescaleDB):
pip install -r requirements-db.txt
docker run -d --name qpinn-ts -p 5432:5432 -e POSTGRES_PASSWORD=postgres timescale/timescaledb-ha:pg16
export QPINN_DB_DSN="postgresql://postgres:postgres@localhost:5432/postgres"   # Windows CMD: set QPINN_DB_DSN=...
python scripts/storage_demo.py --timescale          # применяет db/schema.sql, грузит, те же запросы
Проект/обоснование — docs/ts_storage_design.md; схемы — db/schema.sql (TimescaleDB),
db/schema_duckdb.sql (MVP). Разбор — notebooks/09_storage_demo.ipynb.

## 8. GPU (опционально)
CPU-версия torch достаточна для всех этапов. Если на машине есть NVIDIA GPU:
pip install torch --index-url https://download.pytorch.org/whl/cu126
Код сам определяет устройство (CUDA/CPU).

## 9. 2D осесимметричная PINN (зональные сценарии)
python scripts/train_2d.py --all                    # оба зональных (ночной запуск)
python scripts/train_2d.py --scenario zonal_water_40 --epochs 3000   # быстрее
Сеть 8×128, вход (r,z,t); 2D-осесимметричная невязка + НУ + ГУ h(z) (boiling_zones)
+ адиабатические торцы + данные (датчики r=0/4 мм и редкие снимки поля). Сэмплинг
≤2048 коллокационных точек, пересэмплирование, адаптивные веса (GradNorm).
Метрики: MAE на датчиках (все 20 прогонов), field L2 (отн.), T(r,z) vs FEM в results/2d/.
Приёмка: MAE датчиков ≤5–7 °C, L2 ≤3 %. Разбор — notebooks/06_pinn_2d.ipynb.

## 10. Проверка на чистой машине (с нуля)
1. Python 3.12 (python.org, launcher py) → scripts/bootstrap.bat (создаст .venv, зависимости, ядро qpinn).
2. .venv\Scripts\activate
3. python -m pytest                                  # тесты (зелёные)
4. python scripts/generate_data.py --scenario oil_20 --n-runs 2   # быстрая генерация (2 прогона); полный: --all
5. python scripts/train_all.py --scenario oil_20 --epochs 800     # быстрый PINN
6. jupyter lab → notebooks/03b_dataset_browser.ipynb (Run All) — формулы/каталог/данные
7. jupyter lab → notebooks/08_dashboard.ipynb (Run All) — интерактивный дашборд
Итог: README + этот RUNBOOK достаточны для подъёма проекта на чистой Windows-машине.

## Примечания
- Несколько версий Python не мешают друг другу: версия выбирается командой py -3.12
  (список установленных: py -0). Окружение проекта активируется из .venv.
- Данные (data/processed ≤ 1 ГБ) и чекпоинты (checkpoints/) в git не хранятся —
  регенерируются скриптами; в репозитории лежит только пример (data/sample).
- Ядро Jupyter: выбирайте «Python 3.12 (qpinn)» — регистрируется автоматически
  при scripts/bootstrap.bat (или scripts\install_kernel.bat).
- Linux/macOS: python3.12 -m venv .venv && source .venv/bin/activate &&
  pip install -r requirements.txt && pip install -e .
- CLI-аргументы скриптов могут меняться — актуальная справка: <скрипт> --help.
