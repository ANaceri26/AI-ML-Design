@echo off
cd /d "%~dp0"
call _runtime.cmd door_app.py
if errorlevel 1 echo The step did not finish. See the message above.
pause
