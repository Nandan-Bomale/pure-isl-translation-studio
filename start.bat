@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo [Error] Virtual environment not found at .venv\Scripts\python.exe
    pause
    exit /b 1
)

set "CKPT=checkpoints\best_include_cls.pt"
if not exist "!CKPT!" set "CKPT=checkpoints\best.pt"

if not "%~1"=="" (
    set "choice=%~1"
    goto :dispatch
)

echo ==============================================================
echo   ISL Neural Conversation Studio (Multi-Scale Spotter + Flan-T5)
echo ==============================================================
echo.
echo   [1] High-FPS Conversation Studio Web App (http://localhost:7860)
echo   [2] Desktop 60 FPS Native Tracker (OpenCV Window)
echo   [3] Quit
echo.
set "choice=1"
set /p "choice=Select mode [1-3, default 1]: "

:dispatch
set "choice=%choice: =%"
if "%choice%"=="3" exit /b 0
if "%choice%"=="2" goto :desktop_mode

echo.
netstat -ano | findstr ":7860 " | findstr "LISTENING" >nul
if %errorlevel%==0 (
    echo [Info] Server is already running on http://localhost:7860
    start "" "http://localhost:7860"
    exit /b 0
)

echo [Starting] Launching ISL Conversation Studio on http://localhost:7860 ^(!CKPT!^)...
start "" /b cmd /c "ping -n 8 127.0.0.1 >nul && start "" http://localhost:7860"
".venv\Scripts\python.exe" -u scripts\web_app.py --config configs\include_v2.yaml --checkpoint "!CKPT!" --port 7860
if errorlevel 1 pause
exit /b 0

:desktop_mode
echo.
echo [Starting] Desktop 60 FPS Native Tracker...
echo [Controls] SPACE = Infer gesture ^| C = Clear ^| Q/ESC = Exit
".venv\Scripts\python.exe" -u scripts\live_tracker.py --config configs\include_v2.yaml --checkpoint checkpoints\best.pt
if errorlevel 1 pause
exit /b 0
