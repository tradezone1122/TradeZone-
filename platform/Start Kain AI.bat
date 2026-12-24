@echo off
rem Kain AI - double-click to start on Windows. Needs Python 3.10+ (python.org).
chcp 65001 >nul
cd /d "%~dp0"
set "PY="
where py >nul 2>nul && set "PY=py -3"
if not defined PY where python >nul 2>nul && set "PY=python"
if not defined PY (
  echo Python is not installed. Install Python 3.10 or newer from https://www.python.org/downloads/
  echo and tick "Add python.exe to PATH" during setup, then run this file again.
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" (
  echo First run: preparing Kain AI, this takes a minute and needs internet once...
  %PY% -m venv .venv || goto fail
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -q -r requirements-app.txt || goto fail
)
set UP_AGENT=1
".venv\Scripts\python.exe" run.py --open
pause
exit /b 0
:fail
echo Setup failed. Check your internet connection, delete the .venv folder and try again.
pause
exit /b 1
