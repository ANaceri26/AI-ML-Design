@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" goto deps
where py >nul 2>nul
if errorlevel 1 goto usepython
py -3 -m venv .venv
if errorlevel 1 exit /b 1
goto deps
:usepython
python -m venv .venv
if errorlevel 1 exit /b 1
:deps
if exist ".venv\lab06_setup_ok" goto run
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 exit /b 1
type nul > ".venv\lab06_setup_ok"
:run
set OPENBLAS_NUM_THREADS=1
set OMP_NUM_THREADS=1
".venv\Scripts\python.exe" %*
exit /b %errorlevel%
