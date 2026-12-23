@echo off
REM Starts VibeVoice Studio from the source files, for development.
REM Everyone else: use the installed VibeVoice Studio.exe.
setlocal
cd /d "%~dp0"
set "PYTHONPATH=%~dp0src"
set "PY_EXE=%~dp0venv\Scripts\python.exe"
if not exist "%PY_EXE%" python -m venv venv || goto :failed
"%PY_EXE%" -c "import onnxruntime, tokenizers, soxr, soundfile, sounddevice, docx, scipy, PySide6" 2>nul || "%PY_EXE%" -m pip install -r requirements.txt || goto :failed
"%PY_EXE%" -m vibevoice.main && exit /b 0
:failed
echo VibeVoice Studio could not start, see the messages above.
pause
exit /b 1
