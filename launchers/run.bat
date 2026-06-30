@echo off
title Vision Monitor — AI Patient Surveillance
color 0A

echo.
echo  ============================================================
echo   VISION MONITOR — AI Patient Surveillance System
echo  ============================================================
echo.
echo   Starting services...
echo.

:: Change to the project root directory
cd /d "%~dp0.."

:: Check Python is available
python --version >nul 2>&1
if errorlevel 1 (
    echo  [ERROR] Python not found. Please install Python and try again.
    pause
    exit /b 1
)

:: Check if model exists, train if not
if not exist "models\activity_model.pkl" (
    echo  [INFO] Activity model not found. Training now...
    echo.
    python models\train.py
    echo.
)

echo  [OK] Model ready.
echo  [INFO] Launching Vision Monitor on http://127.0.0.1:5000
echo.
echo  Press Ctrl+C to stop the server.
echo  ============================================================
echo.

python app.py

pause
