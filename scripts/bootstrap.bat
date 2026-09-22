@echo off
if exist ".venv\Scripts\python.exe" goto :have_venv
where py >nul 2>nul
if errorlevel 1 (
  python -m venv .venv || goto :error
) else (
  py -3.12 -m venv .venv || goto :error
)
:have_venv
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
python -m ipykernel install --user --name qpinn --display-name "Python 3.12 (qpinn)"
echo Ядро Jupyter "qpinn" зарегистрировано (Python 3.12 из .venv).
goto :eof
:error
echo Не найден Python 3.12 или py launcher.
echo Установите Python 3.12 с python.org (галочку "Add to PATH" можно не ставить).
echo Проверка: py -0  (список версий) и py -3.12 --version
exit /b 1
