@echo off
setlocal enableextensions
REM VibeVoice Studio launcher.
REM The environment is checked in about a second; packages are installed only
REM when something is missing. The app itself repairs a PyTorch build that
REM does not match the graphics card.

cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"
set "PYTHONUTF8=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"

set "PY_EXE=%~dp0python\python.exe"
if exist "%PY_EXE%" goto :check
set "PY_EXE=%~dp0venv\Scripts\python.exe"
if exist "%PY_EXE%" goto :check

where python >nul 2>nul || (
    echo [VibeVoice] Python was not found. Install Python 3.11 or 3.12 from python.org.
    pause
    exit /b 1
)
echo [VibeVoice] Creating the Python environment...
python -m venv "%~dp0venv"
if not exist "%PY_EXE%" (
    echo [VibeVoice] The environment could not be created.
    pause
    exit /b 1
)

:check
"%PY_EXE%" "%~dp0tools\check_env.py"
if errorlevel 1 (
    echo [VibeVoice] Setup is not complete, see the messages above.
    pause
    exit /b 1
)

"%PY_EXE%" -m vibevoice.main %*
if errorlevel 1 (
    echo.
    echo [VibeVoice] The application stopped with an error.
    pause
)
endlocal
