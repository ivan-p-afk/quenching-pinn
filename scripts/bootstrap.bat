@echo off
where py >nul 2>nul
if %errorlevel%==0 (
  py -3.12 -m venv .venv || goto :error
) else (
  python -m venv .venv || goto :error
)
call .venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
goto :eof
:error
echo Не найден Python 3.12 или py launcher.
echo Установите Python 3.12 с python.org (галочку "Add to PATH" можно не ставить).
echo Проверка: py -0  (список версий) и py -3.12 --version
exit /b 1
