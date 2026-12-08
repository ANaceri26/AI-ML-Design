@echo off
cd /d "%~dp0"
python -m venv .venv
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo Setup complete. Double-click START_DOOR.cmd.
pause
exit /b 0
:failed
echo Setup failed. Check that Python 3.10 or 3.11 is installed and internet is available.
pause
exit /b 1
