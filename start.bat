@echo off
rem One click: set up the venv (first time only), then run the API locally.
cd /d "%~dp0"
title MP289 API (local)

if not exist ".venv\Scripts\python.exe" (
    echo [setup] Creating .venv ...
    py -3.12 -m venv .venv 2>nul || python -m venv .venv
    if errorlevel 1 ( echo Could not create the venv. Is Python installed? & pause & exit /b 1 )
    echo [setup] Installing requirements ...
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 ( echo pip install failed. & pause & exit /b 1 )
)

if not exist "models\model.joblib" echo [warn] models\model.joblib is missing: /predict will return 503.

set PYTHONPATH=src
set MLFLOW_DISABLE_AGENT_HINT=1

rem open the interactive docs a few seconds after the server starts
if not defined NO_BROWSER start "" /min cmd /c "timeout /t 4 >nul & start http://localhost:8000/docs"

echo.
echo  API:  http://localhost:8000      Docs: http://localhost:8000/docs
echo  Press Ctrl+C to stop.
echo.
".venv\Scripts\python.exe" -m uvicorn app.main:app --host 127.0.0.1 --port 8000
pause
