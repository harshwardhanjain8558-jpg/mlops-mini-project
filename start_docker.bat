@echo off
rem One click: start Docker if needed, build mp289-api:1.0 and run it on port 8000.
cd /d "%~dp0"
title MP289 API (Docker)

docker info >nul 2>&1
if errorlevel 1 (
    echo [docker] Starting Docker Desktop ...
    if exist "%LOCALAPPDATA%\Programs\DockerDesktop\Docker Desktop.exe" (
        start "" "%LOCALAPPDATA%\Programs\DockerDesktop\Docker Desktop.exe"
    ) else (
        start "" "%ProgramFiles%\Docker\Docker\Docker Desktop.exe"
    )
    for /l %%i in (1,1,90) do (
        timeout /t 2 >nul
        docker info >nul 2>&1 && goto :ready
    )
    echo Docker did not start in 3 minutes. & pause & exit /b 1
)
:ready

echo [docker] Building mp289-api:1.0 ...
docker build -t mp289-api:1.0 .
if errorlevel 1 ( echo Build failed. & pause & exit /b 1 )

rem remove an old container with the same name, if any
docker rm -f mp289-api >nul 2>&1

if not defined NO_BROWSER start "" /min cmd /c "timeout /t 5 >nul & start http://localhost:8000/docs"

echo.
echo  API:  http://localhost:8000      Docs: http://localhost:8000/docs
echo  Press Ctrl+C to stop (the container is removed when it stops).
echo.
docker run --rm --name mp289-api -p 8000:8000 mp289-api:1.0
pause
