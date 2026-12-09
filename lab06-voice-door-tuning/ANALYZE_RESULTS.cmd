@echo off
cd /d "%~dp0"
call _runtime.cmd workflow.py analyze
if errorlevel 1 echo The step did not finish. See the message above.
pause
