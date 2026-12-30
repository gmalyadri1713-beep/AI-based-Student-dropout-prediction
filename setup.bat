@echo off
cd /d "%~dp0"
title RetainEdu setup
set "PY="
py -3.11 --version >nul 2>&1 && set "PY=py -3.11"
if not defined PY (
  python -c "import sys; sys.exit(sys.version_info[:2] != (3, 11))" >nul 2>&1 && set "PY=python"
)
if not defined PY (
  echo Python 3.11 was not found. Install it from https://www.python.org/downloads/
  echo and select "Add python.exe to PATH".
  pause
  exit /b 1
)
echo Creating the virtual environment...
if not exist venv\Scripts\python.exe %PY% -m venv venv
if errorlevel 1 goto failed
echo Installing packages. This can take several minutes...
venv\Scripts\python.exe -m pip install --upgrade pip
venv\Scripts\python.exe -m pip install -r requirements.txt
if errorlevel 1 goto failed
echo.
echo Setup is complete. Double-click run.bat to start.
pause
exit /b 0
:failed
echo.
echo Setup did not finish. Check the message above and your internet connection.
pause
exit /b 1
