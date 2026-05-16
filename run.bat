@echo off
title NEAT Flappy Bird Launcher

echo =======================================
echo NEAT Flappy Bird - AI Training Launcher
echo =======================================

:: Check if Python is installed
python --version >nul 2>&1
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Python is not installed or not added to PATH.
    echo Please install Python 3.8+ and make sure it's in your PATH.
    pause
    exit /b
)

:: Check if venv folder exists, if not create it
if not exist venv\ (
    echo [INFO] Creating virtual environment...
    python -m venv venv
)

:: Activate the virtual environment
echo [INFO] Activating virtual environment...
call venv\Scripts\activate.bat

:: Install dependencies
echo [INFO] Checking/Installing dependencies from requirements.txt...
pip install -r requirements.txt

:: Start the program
echo.
echo [INFO] Starting NEAT Flappy Bird...
echo.
python flappy_bird.py

:: Pause when the program exits
echo.
echo [INFO] Program finished or was closed.
pause
