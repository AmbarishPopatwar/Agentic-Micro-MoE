@echo off
setlocal enabledelayedexpansion
cd /d "%~dp0"

echo ============================================================
echo   Local Agentic Micro-MoE - Universal Windows Launcher
echo ============================================================

REM Add default uv install paths to current session PATH
set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"

REM 1. Check for uv (installs isolated Python + packages without needing Python/pip)
where uv >nul 2>&1
if %errorlevel% neq 0 (
    echo [1/4] Installing standalone uv package & Python manager...
    powershell -ExecutionPolicy ByPass -NoProfile -Command "irm https://astral.sh/uv/install.ps1 | iex"
    set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"
)

where uv >nul 2>&1
if %errorlevel% neq 0 (
    echo [ERROR] Failed to install uv. Please check your internet connection and retry.
    pause
    exit /b 1
)

REM 2. Create local isolated Python 3.11 environment if missing
if not exist ".venv\Scripts\python.exe" (
    echo [2/4] Setting up isolated Python 3.11 environment in .venv...
    uv venv .venv --python 3.11
    if %errorlevel% neq 0 (
        echo [ERROR] Failed to create virtual environment.
        pause
        exit /b 1
    )
)

REM 3. Install dependencies once (skipped automatically on future runs)
if not exist ".venv\.deps_installed" (
    echo [3/4] Installing PyTorch, Transformers, Gradio, and system libraries...
    echo       (First-time setup takes 1-3 minutes depending on internet speed)
    uv pip install --python ".venv\Scripts\python.exe" -r requirements.txt
    if %errorlevel% neq 0 (
        echo [ERROR] Package installation failed. Check internet connection and retry.
        pause
        exit /b 1
    )
    echo done > ".venv\.deps_installed"
) else (
    echo [3/4] Environment already configured. Skipping installation.
)

REM 4. Verify trained model weights exist


echo [4/4] Launching Agentic Micro-MoE Control Center...
".venv\Scripts\python.exe" src\agent_demo.py
pause