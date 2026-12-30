@echo off
cd /d "%~dp0"
title RetainEdu
if not exist venv\Scripts\python.exe (
  echo Run setup.bat first.
  pause
  exit /b 1
)
start "" /min cmd /c "timeout /t 6 /nobreak >nul & start http://127.0.0.1:5000"
venv\Scripts\python.exe app.py
pause
