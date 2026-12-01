@echo off
rem One click: run the whole pytest suite (needs the .venv from start.bat).
cd /d "%~dp0"
title MP289 tests

if not exist ".venv\Scripts\python.exe" (
    echo No .venv yet. Run start.bat once first. & pause & exit /b 1
)

set MLFLOW_DISABLE_AGENT_HINT=1
".venv\Scripts\python.exe" -m pytest -v
if not defined NO_PAUSE pause
