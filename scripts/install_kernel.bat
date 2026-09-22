@echo off
REM Регистрирует user-level ядро Jupyter "qpinn" -> Python из .venv.
REM Запускать из корня проекта после scripts\bootstrap.bat.
if not exist ".venv\Scripts\python.exe" (
  echo Не найдено окружение .venv. Сначала запустите scripts\bootstrap.bat
  exit /b 1
)
.venv\Scripts\python.exe -m ipykernel install --user --name qpinn --display-name "Python 3.12 (qpinn)"
echo.
echo Ядро qpinn зарегистрировано. В ноутбуке выберите Kernel -^> Change Kernel -^> "Python 3.12 (qpinn)".
