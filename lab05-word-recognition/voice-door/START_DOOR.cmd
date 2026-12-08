@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
  ".venv\Scripts\python.exe" door_app.py
) else if exist "..\..\.venv_cei\Scripts\python.exe" (
  "..\..\.venv_cei\Scripts\python.exe" door_app.py
) else (
  python door_app.py
)
if errorlevel 1 (
  echo Run SETUP_WINDOWS.cmd first if packages are missing.
  pause
)
