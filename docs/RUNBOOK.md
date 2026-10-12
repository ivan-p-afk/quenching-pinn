# Запуск проекта quenching-pinn

PINN-цифровой двойник процесса охлаждения при закалке стали.
Эталонная модель — FEM (scikit-fem), суррогат — PINN (PyTorch), контур качества —
контракты (DbC) и статистический мониторинг (Шухарт, CUSUM).
Все команды ниже актуальны для полной сборки v1.0.0; на ранних этапах
часть скриптов ещё не существует — используйте ноутбуки по порядку.

## Требования
- Windows 10/11 (на Linux — те же команды с другой активацией, см. «Примечания»)
- Python 3.12 (с python.org; галочку «Add python.exe to PATH» НЕ ставить —
  используется launcher py)
- Доступ в интернет при первой установке зависимостей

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
python scripts/train_all.py --scenario oil_20 --epochs 1500   # быстрый PINN (M4)

## 4. Полный цикл (минимальный путь)
python scripts/generate_data.py --all               # 220 прогонов, ~0.5 ГБ (ночной запуск)
python -m qpinn.registry list                       # проверка каталога (220 записей)
python scripts/train_all.py --all --epochs 2000     # чекпоинты PINN (Adam + L-BFGS)
jupyter lab
- notebooks/04_pinn_baseline.ipynb → Run All — обучение/оценка PINN, MAE на датчиках.
- notebooks/03b_dataset_browser.ipynb → Run All — формулы, каталог, просмотр данных.
- notebooks/08_dashboard.ipynb → Run All — интерактивный дашборд.
- Остальные ноутбуки 00..09 выполняются по порядку и содержат объяснения.

PINN (M4): сеть 6×64 (tanh), вход (r,t) нормированные на (R, t_end), выход T.
Лоссы: невязка PDE (1D-радиальная, источник q_фаз из FEM), НУ (T=T0), ГУ
3-го рода (кривая кипения h(T_s)), данные датчиков; адаптивные веса (GradNorm-lite).
Оптимизация: Adam (косинус LR 1e-3→1e-4) + L-BFGS. Обучение — на run00 сценария
(данные через `qpinn.registry.catalog`; по умолчанию data/processed, иначе data/sample).
Контроль качества: MAE на датчиках ≤ 5 °C на номинале; таблица робастности —
mean±std MAE по 20 прогонам сценария (модель обучена на run00):

## 5. Инверсная задача (идентификация HTC, опционально)
python scripts/train_inverse.py --all               # ночной запуск
Разбор — в notebooks/05_pinn_inverse.ipynb.

## 6. Эксперименты с отказами датчиков (SPC)
python scripts/fault_experiments.py                 # отчёты и графики в results/
Разбор — в notebooks/07_spc_monitoring.ipynb.

## 7. Хранилище временных рядов (демо)
python scripts/storage_demo.py                      # DuckDB + Parquet, примеры запросов

## 8. GPU (опционально)
CPU-версия torch достаточна для всех этапов. Если на машине есть NVIDIA GPU:
pip install torch --index-url https://download.pytorch.org/whl/cu121
Код сам определяет устройство (CUDA/CPU).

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
