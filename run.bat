@echo off
setlocal enableextensions enabledelayedexpansion
REM ============================================================
REM VibeVoice Studio - Windows Launcher
REM
REM Uses embedded Python (installed by installer) or falls back to
REM creating a venv with system Python. Verifies all packages.
REM CRITICAL: Auto-installs the correct PyTorch CUDA build for the GPU.
REM ============================================================

cd /d "%~dp0"
set "APP_DIR=%~dp0"
set "SRC_DIR=%APP_DIR%src"

REM --- Try embedded Python first ---
set "PY_EXE=%APP_DIR%python\python.exe"
if exist "%PY_EXE%" (
    echo [VibeVoice] Using embedded Python: %PY_EXE%
    call :patch_pth
    call :verify_packages
    goto :run
)

REM --- Try venv Python ---
set "PY_EXE=%APP_DIR%venv\Scripts\python.exe"
set "PIP_EXE=%APP_DIR%venv\Scripts\pip.exe"
if exist "%PY_EXE%" (
    echo [VibeVoice] Using venv Python: %PY_EXE%
    set "PYTHONPATH=!SRC_DIR!"
    call :verify_packages
    goto :run
)

REM --- No embedded Python - try system Python ---
where python >nul 2>nul
if !errorlevel!==0 (
    echo [VibeVoice] No embedded Python found. Creating venv with system Python...
    python -m venv "%APP_DIR%venv"
    if not exist "%APP_DIR%venv\Scripts\python.exe" (
        echo [VibeVoice] ERROR: Failed to create venv.
        pause
        exit /b 1
    )
    set "PY_EXE=%APP_DIR%venv\Scripts\python.exe"
    set "PIP_EXE=%APP_DIR%venv\Scripts\pip.exe"
    set "PYTHONPATH=!SRC_DIR!"
    echo [VibeVoice] Installing dependencies...
    "%PIP_EXE%" install -r "%APP_DIR%requirements.txt" --only-binary :all:
    if !errorlevel! neq 0 (
        echo [VibeVoice] Retrying without --only-binary...
        "%PIP_EXE%" install -r "%APP_DIR%requirements.txt"
    )
    call :verify_packages
    goto :run
)

echo [VibeVoice] ERROR: Python was not found!
echo Please reinstall VibeVoice Studio (includes embedded Python).
pause
exit /b 1

:verify_packages
echo [VibeVoice] Verifying critical packages...
if exist "%APP_DIR%python\Scripts\pip.exe" (
    set "PIP_EXE=%APP_DIR%python\Scripts\pip.exe"
) else if exist "%APP_DIR%venv\Scripts\pip.exe" (
    set "PIP_EXE=%APP_DIR%venv\Scripts\pip.exe"
) else (
    set "PIP_EXE="
)

REM Upgrade pip and disable version-check notice
if defined PIP_EXE (
    "%PIP_EXE%" install --upgrade pip >nul 2>nul
    "%PIP_EXE%" config set global.disable-pip-version-check true >nul 2>nul
)

REM Verify critical packages
for %%P in (
    "sentencepiece:sentencepiece"
    "tiktoken:tiktoken"
    "tokenizers:tokenizers"
    "safetensors:safetensors"
    "accelerate:accelerate"
    "transformers:transformers"
    "faster_whisper:faster-whisper"
    "librosa:librosa"
    "torchaudio:torchaudio"
    "funasr:funasr"
    "sounddevice:sounddevice"
    "pyannote.audio:pyannote.audio"
    "PySide6-Addons:PySide6-Addons"
) do (
    for /f "tokens=1,2 delims=:" %%A in ("%%P") do (
        "%PY_EXE%" -c "import %%A" >nul 2>nul
        if !errorlevel! neq 0 (
            echo [VibeVoice]   Missing: %%A - installing %%B...
            if defined PIP_EXE (
                "%PIP_EXE%" install %%B --only-binary :all: >nul 2>nul
                if !errorlevel! neq 0 (
                    "%PIP_EXE%" install %%B >nul 2>nul
                )
                "%PY_EXE%" -c "import %%A" >nul 2>nul
                if !errorlevel! equ 0 (
                    echo [VibeVoice]   ✓ %%A installed
                )
            )
        )
    )
)
echo [VibeVoice] Package verification complete.
goto :eof

:patch_pth
set "PYTHON_DIR=%APP_DIR%python"
for %%f in ("%PYTHON_DIR%\python*._pth") do (
    set "PTH_FILE=%%f"
    findstr /C:"!SRC_DIR!" "!PTH_FILE!" >nul 2>nul
    if !errorlevel! neq 0 (
        echo !SRC_DIR!>>"!PTH_FILE!"
    )
)
goto :eof

:run
REM ============================================================
REM CRITICAL: Pre-launch CUDA compatibility check.
REM If torch.cuda.is_available() is False but an NVIDIA GPU is
REM present, auto-install the correct PyTorch build BEFORE the app
REM starts. The user NEVER installs anything manually.
REM ============================================================
echo [VibeVoice] Checking PyTorch CUDA compatibility...
"%PY_EXE%" -c "import torch; exit(0 if torch.cuda.is_available() else 1)" >nul 2>nul
if !errorlevel! neq 0 (
    nvidia-smi --query-gpu=name --format=csv,noheader 2>nul | findstr /I "RTX 50" >nul 2>nul && set "TORCH_INDEX=https://download.pytorch.org/whl/cu128" && echo [VibeVoice] Blackwell GPU detected - installing cu128 PyTorch build...
    if not defined TORCH_INDEX (
        nvidia-smi --query-gpu=name --format=csv,noheader >nul 2>nul
        if !errorlevel! equ 0 (
            set "TORCH_INDEX=https://download.pytorch.org/whl/cu121"
            echo [VibeVoice] Installing cu121 PyTorch build...
        )
    )
    if defined TORCH_INDEX (
        echo [VibeVoice] One-time setup. Please wait...
        if defined PIP_EXE (
            "%PIP_EXE%" install --upgrade --force-reinstall --no-cache-dir torch --index-url "!TORCH_INDEX!"
        ) else (
            "%PY_EXE%" -m pip install --upgrade --force-reinstall --no-cache-dir torch --index-url "!TORCH_INDEX!"
        )
        if !errorlevel! equ 0 (
            echo [VibeVoice]   ✓ PyTorch installed
            if defined PIP_EXE (
                "%PIP_EXE%" install --upgrade bitsandbytes --only-binary :all: >nul 2>nul
            ) else (
                "%PY_EXE%" -m pip install --upgrade bitsandbytes --only-binary :all: >nul 2>nul
            )
            "%PY_EXE%" -c "import torch; print('CUDA:', torch.cuda.is_available())"
        )
    )
)

echo [VibeVoice] Starting...
"%PY_EXE%" -m vibevoice.main %*
if !errorlevel! neq 0 (
    echo.
    echo [VibeVoice] Application exited with error code !errorlevel!.
    pause
)
endlocal
