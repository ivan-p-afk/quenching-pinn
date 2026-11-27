FROM python:3.12-slim

# Не буферизовать stdout/stderr и не писать .pyc — чище логи и образ.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# 1) Зависимости отдельным слоем — кэшируются, пока не меняется requirements.txt.
#    --extra-index-url для CPU-сборки torch указан внутри requirements.txt.
COPY requirements.txt ./
RUN python -m pip install --upgrade pip \
    && python -m pip install -r requirements.txt

# 2) Код проекта (что не копировать — см. .dockerignore).
COPY . .

# 3) Пакет qpinn — ОБЯЗАТЕЛЬНО в editable-режиме (-e):
#    project_root() в src/qpinn/physics/config.py = Path(__file__).resolve().parents[3],
#    он должен указывать на /app, иначе не найдутся configs/ и data/sample.
RUN python -m pip install -e .

# 4) Ядро Jupyter с тем же именем, что и в локальном окружении (docs/RUNBOOK.md).
RUN python -m ipykernel install --name qpinn --display-name "Python 3.12 (qpinn)"

EXPOSE 8888

# Jupyter Lab слушает все интерфейсы контейнера без токена/пароля — для локальной
# проверки достаточно открыть http://localhost:8937 (порт проброшен в compose).
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--allow-root", "--no-browser", "--IdentityProvider.token=", "--ServerApp.password="]
